"""Sampled process RSS during a call, not an exact native allocator peak."""
import os,threading,time


def rss():
    with open('/proc/self/statm') as f:return int(f.read().split()[1])*os.sysconf('SC_PAGE_SIZE')


def measured(fun):
    stop=threading.Event();base=rss();peak=[base]
    def monitor():
        while not stop.wait(.01):peak[0]=max(peak[0],rss())
    t=time.perf_counter();thread=threading.Thread(target=monitor,daemon=True);thread.start()
    try:value=fun()
    finally:
        peak[0]=max(peak[0],rss());stop.set();thread.join()
    return value,time.perf_counter()-t,dict(sampled_peak_RSS_bytes=peak[0],starting_RSS_bytes=base,
        sampled_increment_bytes=max(0,peak[0]-base),memory_sampling_interval_seconds=.01,
        memory_scope='process RSS includes imports/models; sampled, can miss short peaks; monitoring overhead included')
