#ifndef _RECLAIM_LKP_H
#define _RECLAIM_LKP_H

#include <linux/types.h>
#include <linux/rbtree.h>
#include <linux/list.h>
#include <linux/spinlock.h>
#include <linux/mutex.h>
#include <linux/fs.h>
#include <linux/workqueue.h>
#include <linux/completion.h>
#include <linux/bitmap.h>

#define MAX_P_ENTRIES 65536
#define WRITE_EVENTS_MAX 5

struct ext4_reserve_request {
	u64 blocks;
};

struct ext4_reserve_query {
	u64 initial_request;
	u64 physical_reserve_end;
};

#define EXT4_IOC_SET_RESERVE _IOW('f', 90, struct ext4_reserve_request)
#define EXT4_IOC_GET_RESERVE _IOR('f', 91, struct ext4_reserve_query)

struct ext4_sbi_reserve_info {
	u64 last_failed_req;

	struct rb_root reserve_rb_root;
	struct list_head reserve_reclaim_head;
	struct list_head reserve_alloc_head;

	spinlock_t reserve_node_lock;

	struct mutex io_lock;

	DECLARE_BITMAP(reserve_bitmap, MAX_P_ENTRIES);

	struct task_struct *reserve_thread;

};

struct write_event {
	unsigned long jiffies;
	u32 bytes;
};

struct ext4_reserve_node {
	struct rb_node rb_node;
	struct list_head lru_reclaim_list;
	struct list_head lru_alloc_list;

	ino_t ino;

	u64 initial_request;
	u64 physical_reserve_end;

	u64 file_off;
	struct mutex io_lock;
	spinlock_t r_node_lock;

	struct write_event write_events[WRITE_EVENTS_MAX];
	int write_events_idx;
	int write_events_cnt[2];

	u64 thread_idx;

	refcount_t refs;
	bool deleted;
};


struct persistent_entry {
	__u64 ino;
	__u64 req;
	__u64 end;
	__u32 vld;
	__u32 crc;
};

extern void ext4_reserve_init(struct ext4_sb_info *sbi);
extern void ext4_reserve_destroy(struct ext4_sb_info *sbi);

extern int ext4_set_reserve(struct file *file, const void __user *arg);
extern int ext4_get_reserve(struct file *file, void __user *arg);

extern void ext4_reserve_on_evict(struct inode *inode);
extern void ext4_reserve_check_and_record_write(struct inode *inode, ssize_t ret);
extern int reclaim_fixup_range(struct inode *inode, loff_t *offset, loff_t *length);
extern bool ext4_is_reclaim_punch(struct ext4_sb_info *sbi, ino_t ino);

#endif
