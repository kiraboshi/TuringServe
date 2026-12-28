// Linux-only integration check. All wrapped calls reach the real kernel.
#include "llama-mmap.h"
#include "llama-impl.h"
#include <algorithm>
#include <cassert>
#include <cerrno>
#include <cstdlib>
#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>

#ifdef NDEBUG
#error "Assertions required"
#endif

void llama_log_internal(ggml_log_level, const char *, ...) {}
std::string format(const char * fmt, ...) { return fmt; }
extern "C" void ggml_abort(const char *, int, const char *, ...) { std::abort(); }

constexpr size_t chunk = 4u << 20;
constexpr size_t length = 2*chunk + 37;
static char * base;
static int flags;
struct Call { size_t offset, bytes; int advice, rc, error; };
static std::vector<Call> calls;

extern "C" void * __real_mmap(void *,size_t,int,int,int,off_t);
extern "C" int __real_madvise(void *,size_t,int);
extern "C" int __real_posix_madvise(void *,size_t,int);

extern "C" void * __wrap_mmap(void * p,size_t n,int prot,int mode,int fd,off_t off) {
    assert(!base && !p && n==length && prot==PROT_READ && !off);
    flags=mode;
    base=static_cast<char *>(__real_mmap(p,n,prot,mode,fd,off));
    assert(base!=MAP_FAILED);
    return base;
}
extern "C" int __wrap_madvise(void * p,size_t n,int advice) {
    const int rc=__real_madvise(p,n,advice);
    const int saved=errno;
    calls.push_back({size_t(static_cast<char *>(p)-base),n,advice,rc,rc ? saved : 0});
    errno=saved;
    return rc;
}
extern "C" int __wrap_posix_madvise(void * p,size_t n,int advice) {
    const int rc=__real_posix_madvise(p,n,advice);
    calls.push_back({size_t(static_cast<char *>(p)-base),n,advice,rc,rc});
    return rc;
}

// mincore describes residency, while pagemap bit 63 describes this mapping.
// Read only this process's temporary mapping. No frame numbers are needed.
static size_t snapshot(char * addr,size_t page,size_t prefix) {
    const size_t pages=(length+page-1)/page;
    std::vector<unsigned char> resident(pages);
    assert(mincore(addr,length,resident.data())==0);
    int fd=open("/proc/self/pagemap",O_RDONLY|O_CLOEXEC);
    assert(fd>=0);
    std::vector<uint64_t> bits(pages);
    auto bytes=pages*sizeof(uint64_t);
    assert(pread(fd,bits.data(),bytes,(uintptr_t(addr)/page)*sizeof(uint64_t))==ssize_t(bytes));
    close(fd);
    size_t r=0,p=0,r_extra=0,p_extra=0;
    for(size_t i=0;i<pages;++i) {
        bool outside=i*page>=prefix;
        if(resident[i]&1) { ++r; r_extra+=outside; }
        if(bits[i]>>63) { ++p; p_extra+=outside; }
    }
    printf("resident=%zu present=%zu outside_prefix=%zu/%zu\n",r,p,r_extra,p_extra);
    return p-p_extra;
}

static void check(bool bounded,size_t prefix,size_t page) {
    FILE * f=std::tmpfile();
    assert(f && ftruncate(fileno(f),length)==0);
    const int fd=fileno(f);
    for (size_t i : {size_t(0), chunk, length-1}) {
        assert(pwrite(fd,"X",1,i)==1);
    }
    printf("%s prefix=%zu before ",bounded?"bounded":"default",prefix);
    auto * before=static_cast<char *>(__real_mmap(nullptr,length,PROT_READ,MAP_SHARED,fd,0));
    assert(before!=MAP_FAILED);
    snapshot(before,page,prefix);
    assert(munmap(before,length)==0);
    {
        llama_file file(f);
        base=nullptr;
        calls.clear();
        const char * key="TURINGSERVE_BOUNDED_PREFAULT";
        assert((bounded ? setenv(key,"1",1) : unsetenv(key))==0);
        llama_mmap mapping(&file,prefix,false);
        assert(mapping.addr()==base && mapping.size()==length);
        assert(flags==(bounded ? MAP_SHARED : MAP_SHARED|MAP_POPULATE));
        size_t next=0;
        for(auto c:calls) {
            printf("  advice=%d offset=%zu bytes=%zu rc=%d error=%d\n",c.advice,c.offset,c.bytes,c.rc,c.error);
            assert(c.rc==0 && c.error==0 && c.offset==next && next<prefix);
            assert(c.advice==(bounded ? MADV_POPULATE_READ : POSIX_MADV_WILLNEED));
            assert(c.bytes==(bounded ? std::min(chunk,prefix-next) : prefix));
            next+=c.bytes;
        }
        assert(next==prefix);
        printf("  after ");
        const size_t present=snapshot(base,page,prefix);
        assert(present==(prefix+page-1)/page);
        for(size_t i=0;i<length;++i) {
            assert(base[i]==((i==0 || i==chunk || i==length-1) ? 'X' : 0));
        }
        puts("  content=ok");
    }
    fclose(f);
}

int main() {
    const long page=sysconf(_SC_PAGESIZE);
    assert(page>0 && chunk%page==0);
    printf("page=%ld length=%zu\n",page,length);
    for(size_t prefix : {chunk+1,length}) {
        for(bool bounded : {false,true}) check(bounded,prefix,page);
    }
}
