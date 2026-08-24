#include <linux/types.h>
#include <linux/fs.h>
#include <linux/list.h>
#include <linux/workqueue.h>
#include <linux/kthread.h>
#include <linux/crc32c.h>
#include <linux/stddef.h>
#include <linux/errno.h>
#include <linux/fs_struct.h>
#include <linux/log2.h>
#include <linux/kernel.h>
#include <linux/jiffies.h>
#include <linux/mount.h>
#include <linux/file.h>
#include <linux/statfs.h>

#include "ext4.h"
#include "ext4_jbd2.h"

#define ALLOC_STOP_PCT 80
#define RECLAIM_START_PCT 85

#define PERSISTENT_FILE_NAME ".lkp_reserve.bin"
#define P_ENTRY_VALID 1

#define MAX_REQ_RATIO 20
#define THREAD_DELTA 2
#define NODE_PER_RUN 10
#define ENTRY_SIZE sizeof(struct persistent_entry)

#define EXTENT_BLOCKS 32768

#define LKP_DEBUG
#ifdef LKP_DEBUG

enum {
	LKP_LOG_ERROR = 0,
	LKP_LOG_WARN,
	LKP_LOG_INFO,
	LKP_LOG_DEBUG,
};

static int lkp_log_level = LKP_LOG_DEBUG;

#define __lkp_log(sb, level, kern_level, fmt, ...)			\
	do {								\
		if (lkp_log_level >= (level))				\
		ext4_msg((sb), (kern_level),				\
				"LKP: " fmt, ##__VA_ARGS__);		\
	} while (0)

#define debug_error(sb, fmt, ...) \
	__lkp_log(sb, LKP_LOG_ERROR, KERN_ERR, fmt, ##__VA_ARGS__)

#define debug_warn(sb, fmt, ...) \
	__lkp_log(sb, LKP_LOG_WARN, KERN_WARNING, fmt, ##__VA_ARGS__)

#define debug_info(sb, fmt, ...) \
	__lkp_log(sb, LKP_LOG_INFO, KERN_INFO, fmt, ##__VA_ARGS__)

#define debug_debug(sb, fmt, ...) \
	__lkp_log(sb, LKP_LOG_DEBUG, KERN_DEBUG, fmt, ##__VA_ARGS__)

#else

#define debug_error(sb, fmt, ...) do { } while (0)
#define debug_warn(sb, fmt, ...)  do { } while (0)
#define debug_info(sb, fmt, ...)  do { } while (0)
#define debug_debug(sb, fmt, ...) do { } while (0)

#endif

static inline __u32 calc_crc(const struct persistent_entry *entry) {
	return crc32c_le(0, entry, offsetof(struct persistent_entry, crc));
}

static bool entry_valid(const struct persistent_entry *e) {
	if (e->vld != P_ENTRY_VALID)
		return false;
	if (e->ino == 0)
		return false;
	return calc_crc(e) == e->crc;
}

static u64 bitmap_alloc_slot(struct ext4_sb_info *sbi) {
	struct ext4_sbi_reserve_info *ri = &sbi->s_reserve_info;
	u64 idx;

	do {
		idx = find_first_zero_bit(ri->reserve_bitmap, MAX_P_ENTRIES);
		if (idx >= MAX_P_ENTRIES) {
			debug_warn(sbi->s_sb, "[BITMAP] No free slots available in reserve_bitmap");
			break;
		}
	} while (test_and_set_bit(idx, ri->reserve_bitmap));

	if (idx < MAX_P_ENTRIES)
		debug_debug(sbi->s_sb, "[BITMAP] Allocated slot %llu", idx);

	return idx;
}

static void bitmap_free_slot(struct ext4_sb_info *sbi, u64 idx) {
	struct ext4_sbi_reserve_info *ri = &sbi->s_reserve_info;
	debug_debug(sbi->s_sb, "[BITMAP] Freeing slot %llu", idx);
	clear_bit(idx, ri->reserve_bitmap);
}

static u64 fs_usage_pct(struct ext4_sb_info *sbi) {
	struct super_block *sb = sbi->s_sb;
	struct kstatfs st;
	u64 used, total;

	if (!sb || !sb->s_op || !sb->s_op->statfs || !sb->s_root)
		return 0;

	if (sb->s_op->statfs(sb->s_root, &st))
		return 0;

	used = st.f_blocks - st.f_bfree;
	total = used + st.f_bavail;

	if (!total)
		return 0;

	return used * 100 / total;
}

static u64 fs_total_blocks(struct ext4_sb_info *sbi) {
	struct super_block *sb = sbi->s_sb;
	struct kstatfs st;

	if (!sb || !sb->s_op || !sb->s_op->statfs || !sb->s_root)
		return 0;

	if (sb->s_op->statfs(sb->s_root, &st))
		return 0;

	return st.f_blocks;
}

static int persistent_file_read(struct persistent_entry *entry,
		struct ext4_sb_info *sbi,
		struct file *filp, u64 off)
{
	loff_t pos;
	ssize_t ret;

	if (!filp || !entry) {
		debug_error(sbi->s_sb, "[IO_READ] Invalid arguments: filp=%p, entry=%p", filp, entry);
		return -EINVAL;
	}

	if (off > U64_MAX / ENTRY_SIZE) {
		debug_error(sbi->s_sb, "[IO_READ] Offset too large: %llu", off);
		return -EINVAL;
	}

	pos = off * ENTRY_SIZE;
	mutex_lock(&sbi->s_reserve_info.io_lock);

	ret = kernel_read(filp, entry, ENTRY_SIZE, &pos);
	if (ret < 0) {
		debug_error(sbi->s_sb, "[IO_READ] kernel_read failed at off %llu, err %zd", off, ret);
		goto out;
	}

	if (ret != ENTRY_SIZE) {
		debug_error(sbi->s_sb, "[IO_READ] Short read at off %llu: expected %zu, got %zd", off, ENTRY_SIZE, ret);
		ret = -EIO;
		goto out;
	}

	ret = 0;
	debug_debug(sbi->s_sb, "[IO_READ] Successful read at off %llu", off);

out:
	mutex_unlock(&sbi->s_reserve_info.io_lock);
	return ret;
}

static int persistent_file_write(struct persistent_entry * entry,
		struct ext4_sb_info *sbi,
		struct file *filp, u64 off)
{
	loff_t pos;
	ssize_t ret;

	if (!filp) {
		debug_error(sbi->s_sb, "[IO_WRITE] Null filp for offset %llu", off);
		return -EINVAL;
	}

	if (off > U64_MAX / ENTRY_SIZE) {
		debug_error(sbi->s_sb, "[IO_WRITE] Offset too large: %llu", off);
		return -EINVAL;
	}

	pos = off * ENTRY_SIZE;
	mutex_lock(&sbi->s_reserve_info.io_lock);

	entry->crc = calc_crc(entry);

	ret = kernel_write(filp, entry, ENTRY_SIZE, &pos);
	if (ret < 0) {
		debug_error(sbi->s_sb, "[IO_WRITE] kernel_write failed at off %llu, err %zd", off, ret);
		goto out;
	}

	if (ret != ENTRY_SIZE) {
		debug_error(sbi->s_sb, "[IO_WRITE] Short write at off %llu: expected %zu, got %zd", off, ENTRY_SIZE, ret);
		ret = -EIO;
		goto out;
	}

	ret = 0;
	debug_debug(sbi->s_sb, "[IO_WRITE] Successful write for ino %llu at off %llu", entry->ino, off);

out:
	mutex_unlock(&sbi->s_reserve_info.io_lock);
	return ret;
}

static struct file *open_per_mount_file(struct ext4_sb_info *sbi) {
	struct file *filp;
	struct path path;
	struct vfsmount *mnt;

	mnt = vfsmount_for_super(sbi->s_sb);
	if (!mnt) {
		debug_error(sbi->s_sb, "[OPEN] vfsmount_for_super failed");
		return NULL;
	}

	path.dentry = sbi->s_sb->s_root;
	path.mnt = mnt;

	filp = file_open_root(&path, PERSISTENT_FILE_NAME, O_RDWR|O_CREAT, 0666);
	mntput(mnt);

	if (IS_ERR(filp)) {
		debug_error(sbi->s_sb, "[OPEN] file_open_root failed for %s, err %ld",
			    PERSISTENT_FILE_NAME, PTR_ERR(filp));
		return NULL;
	}

	return filp;
}

static void reserve_node_get(struct ext4_reserve_node *node) {
	refcount_inc(&node->refs);
}

static void reserve_node_put(struct ext4_reserve_node *node) {
	if (refcount_dec_and_test(&node->refs)) {
		debug_debug(NULL, "[NODE] Freeing node for ino %lu", node->ino);
		kfree(node);
	}
}

static int persistent_file_delete_entry(struct ext4_sb_info *sbi,
		struct ext4_reserve_node *node)
{
	struct file *filp;
	struct persistent_entry inval_entry;
	u64 target_off = node->file_off;
	int ret = 0;

	memset(&inval_entry, 0, sizeof(inval_entry));
	inval_entry.vld = ~P_ENTRY_VALID;

	filp = open_per_mount_file(sbi);
	if (!filp) {
		debug_error(sbi->s_sb, "[DELETE] Failed to open persistent file for deletion of ino %lu", node->ino);
		return -EIO;
	}

	mutex_lock(&node->io_lock);
	ret = persistent_file_write(&inval_entry, sbi, filp, target_off);
	if (ret) {
		debug_error(sbi->s_sb, "[DELETE] Failed to write invalid entry for ino %lu at off %llu, err %d",
			    node->ino, target_off, ret);
		goto out;
	}
	debug_info(sbi->s_sb, "[DELETE] Successfully invalidated entry for ino %lu on disk", node->ino);

out:
	mutex_unlock(&node->io_lock);
	bitmap_free_slot(sbi, target_off);
	filp_close(filp, NULL);
	return ret;
}

void ext4_reserve_on_evict(struct inode *inode) {
	struct super_block *sb = inode->i_sb;
	struct ext4_sb_info *sbi = EXT4_SB(sb);
	struct ext4_reserve_node *node = NULL;
	struct rb_node *curr;
	int ret;

	debug_debug(sb, "[EVICT] Processing eviction for ino %lu", inode->i_ino);
	spin_lock(&sbi->s_reserve_info.reserve_node_lock);

	// TODO: Refactor
	curr = sbi->s_reserve_info.reserve_rb_root.rb_node;
	while (curr) {
		struct ext4_reserve_node *n =
			rb_entry(curr, struct ext4_reserve_node, rb_node);
		if (inode->i_ino < n->ino)
			curr = curr->rb_left;
		else if (inode->i_ino > n->ino)
			curr = curr->rb_right;
		else {
			node = n;
			break;
		}
	}

	if (!node) {
		debug_debug(sb, "[EVICT] No reserve node found for ino %lu, skipping", inode->i_ino);
		spin_unlock(&sbi->s_reserve_info.reserve_node_lock);
		return;
	}

	node->deleted = true;
	rb_erase(&node->rb_node, &sbi->s_reserve_info.reserve_rb_root);
	RB_CLEAR_NODE(&node->rb_node);
	list_del_init(&node->lru_reclaim_list);
	list_del_init(&node->lru_alloc_list);

	spin_unlock(&sbi->s_reserve_info.reserve_node_lock);

	debug_info(sb, "[EVICT] Removing node for ino %lu from memory and disk", inode->i_ino);
	ret = persistent_file_delete_entry(sbi, node);
	if (ret) {
		debug_error(sb, "[EVICT] delete_entry failed for ino %lu, err %d", inode->i_ino, ret);
	}

	reserve_node_put(node);
}

static int insert_node(struct ext4_sb_info *sbi,
		struct ext4_reserve_node *new)
{
	struct rb_node **link = &sbi->s_reserve_info.reserve_rb_root.rb_node;
	struct rb_node *parent = NULL;
	struct ext4_reserve_node *node;
	ino_t ino = new->ino;
	int ret = 0;

	spin_lock(&sbi->s_reserve_info.reserve_node_lock);

	while (*link) {
		parent = *link;
		node = rb_entry(parent, struct ext4_reserve_node, rb_node);

		if (ino < node->ino)
			link = &(*link)->rb_left;
		else if (ino > node->ino)
			link = &(*link)->rb_right;
		else {
			debug_warn(sbi->s_sb, "[INSERT] Node already exists for ino %lu", ino);
			ret = -EEXIST;
			goto out;
		}
	}

	rb_link_node(&new->rb_node, parent, link);
	rb_insert_color(&new->rb_node, &sbi->s_reserve_info.reserve_rb_root);

	list_add_tail(&new->lru_reclaim_list,
			&sbi->s_reserve_info.reserve_reclaim_head);
	list_add_tail(&new->lru_alloc_list,
			&sbi->s_reserve_info.reserve_alloc_head);

	debug_debug(sbi->s_sb, "[INSERT] Node for ino %lu inserted into RB-tree and LRU lists", ino);

out:
	spin_unlock(&sbi->s_reserve_info.reserve_node_lock);
	return ret;
}

static void remove_node(struct ext4_sb_info *sbi,
		struct ext4_reserve_node *node)
{
	spin_lock(&sbi->s_reserve_info.reserve_node_lock);

	if (RB_EMPTY_NODE(&node->rb_node)) {
		debug_warn(sbi->s_sb, "[REMOVE] Attempted to remove empty node for ino %lu", node->ino);
		goto out;
	}

	rb_erase(&node->rb_node, &sbi->s_reserve_info.reserve_rb_root);
	RB_CLEAR_NODE(&node->rb_node);

	if (!list_empty(&node->lru_reclaim_list))
		list_del_init(&node->lru_reclaim_list);

	if (!list_empty(&node->lru_alloc_list))
		list_del_init(&node->lru_alloc_list);

	debug_debug(sbi->s_sb, "[REMOVE] Node for ino %lu removed from memory structures", node->ino);

out:
	spin_unlock(&sbi->s_reserve_info.reserve_node_lock);
}

static int ext4_reserve_node_recovery(struct ext4_sb_info *sbi) {
	struct file *filp;
	struct persistent_entry entry;
	struct ext4_reserve_node *node;
	u64 off = 0;
	int ret = 0;
	int count = 0;

	debug_info(sbi->s_sb, "[RECOVERY] Starting node recovery from disk");
	filp = open_per_mount_file(sbi);
	if (!filp) {
		debug_error(sbi->s_sb, "[RECOVERY] Persistent file not found, skipping recovery");
		return -EINVAL;
	}

	for (off = 0; off < MAX_P_ENTRIES; off++) {
		ret = persistent_file_read(&entry, sbi, filp, off);

		if (ret) {
			debug_error(sbi->s_sb, "[RECOVERY] Read error at slot %llu, stopping recovery", off);
			ret = 0;
			goto out;
		}

		if (!entry_valid(&entry)) {
			continue;
		}

		debug_debug(sbi->s_sb, "[RECOVERY] Found valid entry: ino %llu, req %llu at slot %llu",
			    entry.ino, entry.req, off);

		node = kzalloc(sizeof(*node), GFP_KERNEL);
		if (!node) {
			debug_error(sbi->s_sb, "[RECOVERY] Memory allocation failed for node %llu", entry.ino);
			ret = -ENOMEM;
			goto out;
		}

		INIT_LIST_HEAD(&node->lru_alloc_list);
		INIT_LIST_HEAD(&node->lru_reclaim_list);
		RB_CLEAR_NODE(&node->rb_node);
		spin_lock_init(&node->r_node_lock);
		mutex_init(&node->io_lock);

		node->ino = (ino_t)entry.ino;
		node->initial_request = entry.req;
		node->physical_reserve_end = entry.end;
		node->file_off = off;
		node->write_events_idx = 0;
		node->write_events_cnt[0] = 0;
		node->write_events_cnt[1] = 0;
		node->thread_idx = 0;
		refcount_set(&node->refs, 1);
		node->deleted = false;

		ret = insert_node(sbi, node);
		if (ret) {
			debug_error(sbi->s_sb, "[RECOVERY] Failed to insert recovered node %lu", node->ino);
			kfree(node);
			ret = 0;
			continue;
		}

		set_bit(off, sbi->s_reserve_info.reserve_bitmap);
		count++;
	}
out:
	filp_close(filp, NULL);
	debug_info(sbi->s_sb, "[RECOVERY] Completed. Recovered %d nodes", count);
	return ret;
}

static struct ext4_reserve_node *ext4_search_node(struct ext4_sb_info *sbi,
		ino_t ino)
{
	struct rb_node *curr = sbi->s_reserve_info.reserve_rb_root.rb_node;
	struct ext4_reserve_node *node = NULL;

	spin_lock(&sbi->s_reserve_info.reserve_node_lock);
	while (curr) {
		node = rb_entry(curr, struct ext4_reserve_node, rb_node);
		if (ino < node->ino)
			curr = curr->rb_left;
		else if (ino > node->ino)
			curr = curr->rb_right;
		else{
			reserve_node_get(node);
			goto out;
		}
	}
out:
	spin_unlock(&sbi->s_reserve_info.reserve_node_lock);
	return curr ? node : NULL;
}

int ext4_get_reserve(struct file *file, void __user *arg) {
	struct ext4_reserve_query req;
	struct inode *inode = file->f_inode;
	struct super_block *sb = inode->i_sb;
	struct ext4_sb_info *sbi = EXT4_SB(sb);
	struct ext4_reserve_node *node;
	int ret = 0;

	if (!file)
		return -EINVAL;

	memset(&req, 0, sizeof(req));

	node = ext4_search_node(sbi, inode->i_ino);
	if (!node) {
		debug_info(sb, "[NEW_IOCTL] No reserve found for ino %lu", inode->i_ino);
		return -ENOENT;
	}

	mutex_lock(&node->io_lock);

	if (node->deleted) {
		debug_warn(sb, "[NEW_IOCTL] Node for ino %lu marked deleted", inode->i_ino);
		ret = -ENOENT;
		goto out;
	}

	req.initial_request = node->initial_request;
	req.physical_reserve_end = node->physical_reserve_end;

	if (copy_to_user(arg, &req, sizeof(req))) {
		debug_error(sb, "[NEW_IOCTL] copy_to_user failed for ino %lu",
			    inode->i_ino);
		ret = -EFAULT;
	}

out:
	mutex_unlock(&node->io_lock);
	reserve_node_put(node);
	return ret;
}

int ext4_set_reserve(struct file *file, const void __user *arg) {
	struct ext4_reserve_request req;
	struct inode *inode = file->f_inode;
	struct super_block *sb = inode->i_sb;
	struct ext4_sb_info *sbi = EXT4_SB(sb);
	struct ext4_reserve_node *node = NULL;
	struct persistent_entry entry;
	struct file *persistent_file;
	u64 off;
	int ret = 0;
	bool to_free = 0;
	u64 max_req;

	if (copy_from_user(&req, arg, sizeof(req))) {
		debug_error(sb, "[IOCTL] copy_from_user failed for ino %lu", inode->i_ino);
		return -EFAULT;
	}

	debug_info(sb, "[IOCTL] Set reserve request for ino %lu: %llu blocks", inode->i_ino, req.blocks);

	max_req = fs_total_blocks(sbi) / MAX_REQ_RATIO;
	if (!file || req.blocks > max_req) {
		debug_error(sb, "[IOCTL] Invalid request for ino %lu: %llu blocks (Max: %llu)",
			    inode->i_ino, req.blocks, max_req);
		return -EINVAL;
	}

	persistent_file = open_per_mount_file(sbi);
	if (!persistent_file) {
		debug_error(sb, "[IOCTL] Failed to open persistent file for ino %lu", inode->i_ino);
		return -EAGAIN;
	}

	node = ext4_search_node(sbi, inode->i_ino);
	if (node) {
		debug_debug(sb, "[IOCTL] Node exists for ino %lu, updating request", inode->i_ino);
		mutex_lock(&node->io_lock);
		if (node->deleted) {
			debug_warn(sb, "[IOCTL] Node for ino %lu was marked for deletion", inode->i_ino);
			ret = -EINVAL;
			goto out_exist;
		}
		off = node->file_off;

		entry.ino = inode->i_ino;
		entry.req = req.blocks;
		entry.end = node->physical_reserve_end;
		entry.vld = P_ENTRY_VALID;

		ret = persistent_file_write(&entry, sbi, persistent_file, off);
		if (ret) {
			debug_error(sb, "[IOCTL] Disk update failed for existing node %lu, err %d", inode->i_ino, ret);
			goto out_exist;
		}

		node->initial_request = req.blocks;
		debug_info(sb, "[IOCTL] Successfully updated reserve for ino %lu to %llu", inode->i_ino, req.blocks);
		goto out_exist;
	}

	debug_debug(sb, "[IOCTL] Creating new reserve node for ino %lu", inode->i_ino);
	node = kzalloc(sizeof(*node), GFP_KERNEL);
	if (!node) {
		debug_error(sb, "[IOCTL] OOM while creating node for ino %lu", inode->i_ino);
		ret = -ENOMEM;
		goto just_close;
	}

	INIT_LIST_HEAD(&node->lru_alloc_list);
	INIT_LIST_HEAD(&node->lru_reclaim_list);
	RB_CLEAR_NODE(&node->rb_node);
	spin_lock_init(&node->r_node_lock);
	mutex_init(&node->io_lock);
	node->write_events_idx = 0;
	node->write_events_cnt[0] = 0;
	node->write_events_cnt[1] = 0;
	node->thread_idx = 0;
	refcount_set(&node->refs, 1);
	node->deleted = false;
	node->ino = inode->i_ino;
	node->initial_request = req.blocks;

	inode_lock(inode);
	node->physical_reserve_end = ALIGN(inode->i_size, sbi->s_sb->s_blocksize)
		>> sbi->s_sb->s_blocksize_bits;
	inode_unlock(inode);

	mutex_lock(&node->io_lock);
	ret = insert_node(sbi, node);
	if (ret) {
		debug_error(sb, "[IOCTL] Insertion failed for new node %lu, err %d", node->ino, ret);
		to_free = 1;
		ret = 0;
		goto out;
	}

	off = bitmap_alloc_slot(sbi);
	if (off >= MAX_P_ENTRIES) {
		debug_error(sb, "[IOCTL] No slots in reserve bitmap for new ino %lu", node->ino);
		remove_node(sbi, node);
		to_free = 1;
		ret = -ENOSPC;
		goto out;
	}
	node->file_off = off;

	entry.ino = node->ino;
	entry.req = node->initial_request;
	entry.end = node->physical_reserve_end;
	entry.vld = P_ENTRY_VALID;

	ret = persistent_file_write(&entry, sbi, persistent_file, off);
	if (ret) {
		debug_error(sb, "[IOCTL] Disk write failed for new node %lu at slot %llu, err %d", node->ino, off, ret);
		remove_node(sbi, node);
		bitmap_free_slot(sbi, off);
		to_free = 1;
		goto out;
	}
	debug_info(sb, "[IOCTL] New reserve established for ino %lu: %llu blocks at slot %llu",
		   node->ino, node->initial_request, off);

out:
	mutex_unlock(&node->io_lock);
	if (to_free)
		kfree(node);
just_close:
	filp_close(persistent_file, NULL);
	return ret;
out_exist:
	mutex_unlock(&node->io_lock);
	reserve_node_put(node);
	filp_close(persistent_file, NULL);
	return ret;
}

struct ext4_reserve_node *get_next_reclaim_node(struct ext4_sb_info *sbi)
{
	struct ext4_reserve_node *node = NULL;
	struct list_head *head = &sbi->s_reserve_info.reserve_reclaim_head;

	spin_lock(&sbi->s_reserve_info.reserve_node_lock);
	if (list_empty(head)) {
		debug_debug(sbi->s_sb, "[RECLAIM_QUEUE] Queue is empty");
		goto out;
	}

	node = list_first_entry(head, struct ext4_reserve_node, lru_reclaim_list);
	reserve_node_get(node);
	list_move_tail(&node->lru_reclaim_list, head);
	debug_debug(sbi->s_sb, "[RECLAIM_QUEUE] Picked ino %lu", node->ino);

out:
	spin_unlock(&sbi->s_reserve_info.reserve_node_lock);
	return node;
}

static struct ext4_reserve_node *get_next_alloc_node(struct ext4_sb_info *sbi)
{
	struct ext4_reserve_node *node = NULL;
	struct list_head *head = &sbi->s_reserve_info.reserve_alloc_head;

	spin_lock(&sbi->s_reserve_info.reserve_node_lock);
	if (list_empty(head)) {
		debug_debug(sbi->s_sb, "[ALLOC_QUEUE] Queue is empty");
		goto out;
	}

	node = list_first_entry(head, struct ext4_reserve_node, lru_alloc_list);
	reserve_node_get(node);
	list_move_tail(&node->lru_alloc_list, head);
	debug_debug(sbi->s_sb, "[ALLOC_QUEUE] Picked ino %lu", node->ino);

out:
	spin_unlock(&sbi->s_reserve_info.reserve_node_lock);
	return node;
}

static void ext4_reserve_node_record_write(struct ext4_reserve_node *node,
		u32 bytes)
{
	spin_lock(&node->r_node_lock);

	node->write_events[node->write_events_idx].jiffies = jiffies;
	node->write_events[node->write_events_idx].bytes = bytes;
	node->write_events_idx =
		(node->write_events_idx + 1) % WRITE_EVENTS_MAX;

	if (node->write_events_cnt[0] < WRITE_EVENTS_MAX)
		node->write_events_cnt[0]++;
	if (node->write_events_cnt[1] < WRITE_EVENTS_MAX)
		node->write_events_cnt[1]++;

	spin_unlock(&node->r_node_lock);
	debug_debug(NULL, "[STATS] Recorded write for ino %lu: %u bytes", node->ino, bytes);
}

void ext4_reserve_check_and_record_write(struct inode *inode, ssize_t ret) {
	struct ext4_sb_info *sbi = EXT4_SB(inode->i_sb);
	struct ext4_reserve_node *node = ext4_search_node(sbi, inode->i_ino);

	if (!node)
		return;
	ext4_reserve_node_record_write(node, (u32)ret);
	reserve_node_put(node);
}

static u64 get_rate(struct ext4_reserve_node *node, int which) {
	int cnt, i, start;
	u64 weighted_rate = 0;
	u32 weights[4] = {1, 2, 3, 4};
	u32 total_w = 0;

	spin_lock(&node->r_node_lock);

	cnt = node->write_events_cnt[which];
	if (cnt < 2) {
		spin_unlock(&node->r_node_lock);
		return 0;
	}

	start = (node->write_events_idx - cnt + WRITE_EVENTS_MAX)
		% WRITE_EVENTS_MAX;

	for (i = 1; i < cnt; i++) {
		int idx1 = (start + i - 1) % WRITE_EVENTS_MAX;
		int idx2 = (start + i) % WRITE_EVENTS_MAX;

		u64 b2 = node->write_events[idx2].bytes;

		unsigned long t1 = node->write_events[idx1].jiffies;
		unsigned long t2 = node->write_events[idx2].jiffies;

		unsigned long delta_ms = jiffies_to_msecs(t2 - t1);
		u64 delta_bytes = b2;

		u64 rate;

		if (delta_ms == 0)
			delta_ms = 1;
		rate = (delta_bytes * 1000) / delta_ms;

		weighted_rate += rate * weights[i - 1];
		total_w += weights[i - 1];
	}
	if(which) node->write_events_cnt[which] = 0;
	spin_unlock(&node->r_node_lock);
	return weighted_rate / total_w;
}

static u64 alloc_score(struct ext4_reserve_node *node) {
	u64 rate = get_rate(node, 0);
	return rate * THREAD_DELTA * 2;
}

static u64 reclaim_score(struct ext4_reserve_node *node) {
	u64 rate = get_rate(node, 1);
	return rate * THREAD_DELTA * 2;
}

static void do_alloc(struct ext4_sb_info *sbi, u64 curr_idx) {
	struct ext4_reserve_node *node;
	struct inode *inode;
	u64 isize_bytes, isize_blocks;
	u64 start_blk, len_blk, gap_blk;
	loff_t start, len;
	u64 score;
	struct vfsmount *mnt;
	struct path path;
	struct dentry *dentry;
	struct file *filp, *persistent_file;
	int err, credits;
	handle_t *handle;
	struct persistent_entry entry;

	mnt = vfsmount_for_super(sbi->s_sb);
	if (!mnt) {
		debug_error(sbi->s_sb, "[DO_ALLOC] vfsmount_for_super failed");
		return;
	}

	if (fs_usage_pct(sbi) >= ALLOC_STOP_PCT) {
		debug_warn(sbi->s_sb, "[DO_ALLOC] FS usage %llu%% >= ALLOC_STOP_PCT, aborting", fs_usage_pct(sbi));
		mntput(mnt);
		return;
	}

	persistent_file = open_per_mount_file(sbi);
	if (!persistent_file) {
		debug_error(sbi->s_sb, "[DO_ALLOC] Failed to open persistent file");
		mntput(mnt);
		return;
	}

	for (int i = 0; i < NODE_PER_RUN; i++) {
		node = get_next_alloc_node(sbi);
		if (!node)
			break;

		mutex_lock(&node->io_lock);
		if (node->deleted) {
			debug_debug(sbi->s_sb, "[DO_ALLOC] Skipping deleted node %lu", node->ino);
			goto loop_unlock;
		}

		if (node->thread_idx == curr_idx) {
			debug_debug(sbi->s_sb, "[DO_ALLOC] Skipping repeat node %lu", node->ino);
			goto loop_unlock;
		}
		node->thread_idx = curr_idx;


		inode = ext4_iget(sbi->s_sb, node->ino, EXT4_IGET_NORMAL);
		if (IS_ERR(inode)) {
			debug_error(sbi->s_sb, "[DO_ALLOC] ext4_iget failed for ino %lu, err %ld",
				    node->ino, PTR_ERR(inode));
			goto loop_unlock;
		}

		isize_bytes = i_size_read(inode);
		isize_blocks = ALIGN(isize_bytes, sbi->s_sb->s_blocksize)
			>> sbi->s_sb->s_blocksize_bits;
		start_blk = max(node->physical_reserve_end, isize_blocks);
		if (node->initial_request <= start_blk) {
			debug_debug(sbi->s_sb, "[DO_ALLOC] Ino %lu: Already satisfied", node->ino);
			goto iput_out;
		}


		if(node->physical_reserve_end >= isize_blocks)
			gap_blk = node->physical_reserve_end - isize_blocks;
		else
			gap_blk = 0;

		score = max(alloc_score(node) >> sbi->s_sb->s_blocksize_bits,
				1ULL);

		len_blk = score;

		if(len_blk > gap_blk)
			len_blk = ALIGN(len_blk - gap_blk, EXTENT_BLOCKS);
		else
			len_blk = 0;

		if(node->initial_request - start_blk < len_blk)
			len_blk = node->initial_request - start_blk;

		if (len_blk == 0)
			goto iput_out;

		start = (loff_t)start_blk << sbi->s_sb->s_blocksize_bits;
		len = (loff_t)len_blk << sbi->s_sb->s_blocksize_bits;

		debug_info(sbi->s_sb, "[DO_ALLOC] Processing Ino %lu: score %llu, allocating %llu blocks",
			   node->ino, score, len_blk);

		dentry = d_obtain_alias(igrab(inode));
		if (IS_ERR(dentry)) {
			debug_error(sbi->s_sb, "[DO_ALLOC] d_obtain_alias failed for ino %lu", node->ino);
			goto iput_out;
		}

		path.dentry = dentry;
		path.mnt = mnt;
		filp = dentry_open(&path, O_WRONLY, current_cred());
		dput(dentry);

		if (IS_ERR(filp)) {
			debug_error(sbi->s_sb, "[DO_ALLOC] dentry_open failed for ino %lu", node->ino);
			goto iput_out;
		}

		entry.ino = node->ino;
		entry.req = node->initial_request;
		entry.end = start_blk + len_blk;
		entry.vld = P_ENTRY_VALID;

		credits = EXT4_DATA_TRANS_BLOCKS(sbi->s_sb) +
			EXT4_META_TRANS_BLOCKS(sbi->s_sb) + 4;
		handle = ext4_journal_start(inode, EXT4_HT_MISC, credits);

		err = persistent_file_write(&entry, sbi, persistent_file,
				node->file_off);
		if (err) {
			debug_error(sbi->s_sb, "[DO_ALLOC] Disk write failed for ino %lu, err %d", node->ino, err);
			goto handle_out;
		}

		err = ext4_fallocate(filp, FALLOC_FL_KEEP_SIZE, start, len);

		if (!err) {
			node->physical_reserve_end = start_blk + len_blk;
			debug_info(sbi->s_sb, "[DO_ALLOC] Ino %lu: Successfully allocated %llu blocks",
				   node->ino, len_blk);
		} else {
			debug_error(sbi->s_sb, "[DO_ALLOC] ext4_fallocate failed for ino %lu, err %d",
				    node->ino, err);
		}

handle_out:
		ext4_journal_stop(handle);
		filp_close(filp, NULL);
iput_out:
		iput(inode);
loop_unlock:
		mutex_unlock(&node->io_lock);
		reserve_node_put(node);
		if (fs_usage_pct(sbi) >= ALLOC_STOP_PCT)
			break;
	}
	mntput(mnt);
	filp_close(persistent_file, NULL);
}

static int reclaim_from_node(struct super_block *sb,
		struct ext4_reserve_node *node,
		struct file *persistent_file,
		u64 *freed)
{
	struct ext4_sb_info *sbi = EXT4_SB(sb);
	struct inode *inode;
	struct dentry *dentry;
	struct path path;
	struct file *filp;
	struct persistent_entry entry;
	u64 isize_blocks, reserve_blocks, slack_blocks, reclaim_blocks, len_blocks, score;
	loff_t punch_start, punch_len;
	handle_t *handle;
	int credits;
	int err = 0;

	*freed = 0;
	inode = ext4_iget(sb, node->ino, EXT4_IGET_NORMAL);
	if (IS_ERR(inode)) {
		debug_error(sb, "[RECLAIM_NODE] ext4_iget failed for ino %lu", node->ino);
		return PTR_ERR(inode);
	}

	isize_blocks = ALIGN(i_size_read(inode), sb->s_blocksize)
		>> sb->s_blocksize_bits;
	reserve_blocks = node->physical_reserve_end;

	if (reserve_blocks <= isize_blocks) {
		debug_debug(sb, "[RECLAIM_NODE] Ino %lu: No slack to reclaim", node->ino);
		iput(inode);
		return 0;
	}

	slack_blocks = reserve_blocks - isize_blocks;

	score = reclaim_score(node) >> sbi->s_sb->s_blocksize_bits;
	len_blocks = score;
	if(slack_blocks > len_blocks)
		reclaim_blocks = slack_blocks - len_blocks;
	else
		reclaim_blocks = 0;

	if (reclaim_blocks == 0) {
		iput(inode);
		return 0;
	}

	punch_start = (loff_t)(reserve_blocks - reclaim_blocks)
		<< sb->s_blocksize_bits;
	punch_len   = (loff_t)reclaim_blocks << sb->s_blocksize_bits;

	if (punch_len == 0) {
		iput(inode);
		return 0;
	}

	debug_info(sb, "[RECLAIM_NODE] Ino %lu: Reclaiming %llu blocks", node->ino, reclaim_blocks);

	dentry = d_obtain_alias(igrab(inode));
	if (IS_ERR(dentry)) {
		debug_error(sb, "[RECLAIM_NODE] d_obtain_alias failed for ino %lu", node->ino);
		iput(inode);
		return PTR_ERR(dentry);
	}

	path.dentry = dentry;
	path.mnt = vfsmount_for_super(sbi->s_sb);
	filp = dentry_open(&path, O_RDWR | O_LARGEFILE, current_cred());
	mntput(path.mnt);
	dput(dentry);

	if (IS_ERR(filp)) {
		debug_error(sb, "[RECLAIM_NODE] dentry_open failed for ino %lu", node->ino);
		iput(inode);
		return PTR_ERR(filp);
	}

	credits = EXT4_DATA_TRANS_BLOCKS(sb) +
		EXT4_META_TRANS_BLOCKS(sb) + 4;
	handle = ext4_journal_start(inode, EXT4_HT_MISC, credits);
	if (IS_ERR(handle)) {
		debug_error(sb, "[RECLAIM_NODE] journal_start failed for ino %lu", node->ino);
		filp_close(filp, NULL);
		iput(inode);
		return PTR_ERR(handle);
	}

	err = ext4_punch_hole(filp, punch_start, punch_len);
	if (err) {
		debug_error(sb, "[RECLAIM_NODE] ext4_punch_hole failed for ino %lu, err %d", node->ino, err);
		ext4_journal_stop(handle);
		filp_close(filp, NULL);
		iput(inode);
		return err;
	}

	entry.ino = node->ino;
	entry.req = node->initial_request;
	entry.end = reserve_blocks - reclaim_blocks;
	entry.vld = P_ENTRY_VALID;

	err = persistent_file_write(&entry, sbi, persistent_file, node->file_off);
	if (err) {
		debug_error(sb, "[RECLAIM_NODE] Disk write failed after punch for ino %lu, err %d", node->ino, err);
		ext4_journal_stop(handle);
		filp_close(filp, NULL);
		iput(inode);
		return err;
	}

	ext4_journal_stop(handle);

	node->physical_reserve_end = reserve_blocks - reclaim_blocks;
	*freed = reclaim_blocks;

	debug_info(sb, "[RECLAIM_NODE] Ino %lu: Successfully reclaimed %llu blocks", node->ino, *freed);

	filp_close(filp, NULL);
	iput(inode);
	return 0;
}

static void do_reclaim(struct ext4_sb_info *sbi, u64 curr_idx) {
	struct ext4_reserve_node *node;
	struct vfsmount *mnt;
	struct file *persistent_file;
	u64 freed = 0, tot_freed = 0;
	int ret;

	mnt = vfsmount_for_super(sbi->s_sb);
	if (!mnt) {
		debug_error(sbi->s_sb, "[DO_RECLAIM] vfsmount_for_super failed");
		return;
	}

	if (fs_usage_pct(sbi) < RECLAIM_START_PCT) {
		debug_debug(sbi->s_sb, "[DO_RECLAIM] FS usage %llu%% < RECLAIM_START_PCT, skipping", fs_usage_pct(sbi));
		mntput(mnt);
		return;
	}

	persistent_file = open_per_mount_file(sbi);
	if (!persistent_file) {
		debug_error(sbi->s_sb, "[DO_RECLAIM] Failed to open persistent file");
		mntput(mnt);
		return;
	}

	for (int i = 0; i < NODE_PER_RUN; i++) {
		node = get_next_reclaim_node(sbi);
		if (!node)
			break;

		mutex_lock(&node->io_lock);
		if (node->deleted) {
			debug_debug(sbi->s_sb, "[DO_RECLAIM] Skipping deleted node %lu", node->ino);
			goto loop_unlock;
		}

		if (node->thread_idx == curr_idx) {
			debug_debug(sbi->s_sb, "[DO_RECLAIM] Skipping repeat node %lu", node->ino);
			goto loop_unlock;
		}
		node->thread_idx = curr_idx;

		ret = reclaim_from_node(sbi->s_sb, node, persistent_file, &freed);
		if (ret) {
			debug_error(sbi->s_sb, "[DO_RECLAIM] reclaim_from_node failed for ino %lu, err %d",
				    node->ino, ret);
		} else {
			tot_freed += freed;
		}

loop_unlock:
		mutex_unlock(&node->io_lock);
		reserve_node_put(node);
		if (fs_usage_pct(sbi) < RECLAIM_START_PCT)
			break;
	}

	debug_info(sbi->s_sb, "[DO_RECLAIM] Cycle finished. Total reclaimed: %llu blocks", tot_freed);
	mntput(mnt);
	filp_close(persistent_file, NULL);
}

static int ext4_reserve_thread(void *data) {
	struct ext4_sb_info *sbi = data;
	int ret;
	u64 idx = 0;

	debug_info(sbi->s_sb, "[THREAD] Waiting for read-write mount...");
	while (sb_rdonly(sbi->s_sb)) {
		schedule_timeout_interruptible(HZ / 10);
		if (kthread_should_stop())
			return 0;
	}

	schedule_timeout_interruptible(HZ / 10);
	ret = ext4_reserve_node_recovery(sbi);
	if (ret) {
		debug_error(sbi->s_sb, "[THREAD] Recovery failed with %d, thread exiting", ret);
		sbi->s_reserve_info.reserve_thread = NULL;
		return 0;
	}

	debug_info(sbi->s_sb, "[THREAD] Entering main loop");
	while (!kthread_should_stop()) {
		schedule_timeout_interruptible(THREAD_DELTA * HZ);
		if (kthread_should_stop())
			break;

		debug_debug(sbi->s_sb, "[THREAD] Running allocation cycle");
		do_alloc(sbi, ++idx);

		schedule_timeout_interruptible(THREAD_DELTA * HZ);
		if (kthread_should_stop())
			break;

		debug_debug(sbi->s_sb, "[THREAD] Running reclaim cycle");
		do_reclaim(sbi, ++idx);
	}

	debug_info(sbi->s_sb, "[THREAD] Thread stopping");
	return 0;
}



int reclaim_fixup_range(struct inode *inode, loff_t *offset, loff_t *length) {
	loff_t i_size, end;
	struct super_block *sb = inode->i_sb;

	if (!ext4_is_reclaim_punch(EXT4_SB(sb), inode->i_ino))
		return 0;

	i_size = inode->i_size;
	end = *offset + *length;

	if (*offset < i_size) {
		debug_debug(sb, "[FIXUP] Ino %lu: Adjusting offset from %llu to %llu due to user write",
			    inode->i_ino, *offset, (u64)round_up(i_size, sb->s_blocksize));
		*offset = round_up(i_size, sb->s_blocksize);
	}

	if (*offset >= end) {
		debug_debug(sb, "[FIXUP] Ino %lu: Write fully consumed reservation", inode->i_ino);
		return -ENODATA;
	}

	*length = end - *offset;
	return 0;
}

bool ext4_is_reclaim_punch(struct ext4_sb_info *sbi, ino_t ino) {
	struct ext4_reserve_node *node = ext4_search_node(sbi, ino);
	if (!node)
		return false;
	debug_debug(sbi->s_sb, "[PUNCH_HOLE] It's ours brothers");
	reserve_node_put(node);
	return true;
}

void ext4_reserve_init(struct ext4_sb_info *sbi) {
	debug_info(sbi->s_sb, "[INIT] Initializing EXT4 Reserve System");

	INIT_LIST_HEAD(&sbi->s_reserve_info.reserve_reclaim_head);
	INIT_LIST_HEAD(&sbi->s_reserve_info.reserve_alloc_head);
	sbi->s_reserve_info.reserve_rb_root = RB_ROOT;

	spin_lock_init(&sbi->s_reserve_info.reserve_node_lock);
	mutex_init(&sbi->s_reserve_info.io_lock);
	bitmap_zero(sbi->s_reserve_info.reserve_bitmap, MAX_P_ENTRIES);

	sbi->s_reserve_info.reserve_thread = kthread_run(ext4_reserve_thread, sbi, "ext4_reserve");
	if (IS_ERR(sbi->s_reserve_info.reserve_thread)) {
		debug_error(sbi->s_sb, "[INIT] Failed to create reserve thread, err %ld",
			    PTR_ERR(sbi->s_reserve_info.reserve_thread));
		sbi->s_reserve_info.reserve_thread = NULL;
	} else {
		debug_info(sbi->s_sb, "[INIT] Reserve thread started successfully");
	}
}

void ext4_reserve_destroy(struct ext4_sb_info *sbi) {
	struct rb_node *rb;
	struct ext4_reserve_node *node;

	debug_info(sbi->s_sb, "[DESTROY] Tearing down Reserve System");

	if (sbi->s_reserve_info.reserve_thread) {
		debug_info(sbi->s_sb, "[DESTROY] Stopping reserve thread");
		kthread_stop(sbi->s_reserve_info.reserve_thread);
	}

	spin_lock(&sbi->s_reserve_info.reserve_node_lock);

	for (rb = rb_first(&sbi->s_reserve_info.reserve_rb_root);
			rb;
	    ) {
		node = rb_entry(rb, struct ext4_reserve_node, rb_node);

		/* move to next before erase */
		rb = rb_next(rb);

		rb_erase(&node->rb_node,
				&sbi->s_reserve_info.reserve_rb_root);

		if (!list_empty(&node->lru_reclaim_list))
			list_del_init(&node->lru_reclaim_list);

		if (!list_empty(&node->lru_alloc_list))
			list_del_init(&node->lru_alloc_list);

		kfree(node);
	}

	spin_unlock(&sbi->s_reserve_info.reserve_node_lock);
	debug_info(sbi->s_sb, "[DESTROY] Teardown complete");
}
