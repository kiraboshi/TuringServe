// Linux-only, link the actual mmap implementation and wrap its three syscalls.
// No model, backend or server required. Build instructions in bounded-prefault.md.
#include "llama-mmap.h"
#include "qwen4-demand-map.h"
#include "llama-impl.h"
#include <cassert>
#include <cerrno>
#include <cstdlib>
#include <cstring>
#include <sys/mman.h>
#include <unistd.h>

#ifdef NDEBUG
#error "Run this test with assertions enabled"
#endif

void llama_log_internal(ggml_log_level, const char *, ...) {}
std::string format(const char * fmt, ...) { return fmt; }
extern "C" void ggml_abort(const char *, int, const char *, ...) { std::abort(); }

constexpr size_t chunk = 4u << 20;
constexpr size_t bytes = 2*chunk + 37;
struct Call {
    int advice;
    size_t offset, length;
};
static std::vector<Call> calls;
static char * base;
static int flags, fail_at;
static bool fail_advice;

extern "C" void * __real_mmap(void *, size_t, int, int, int, off_t);
extern "C" void * __wrap_mmap(void * p, size_t n, int prot, int mode, int fd, off_t off) {
    assert(!base && !p && n==bytes && off==0 && prot==PROT_READ);
    flags=mode;
    base=static_cast<char *>(__real_mmap(p,n,prot,mode,fd,off));
    return base;
}
extern "C" int __wrap_madvise(void * p, size_t n, int advice) {
    assert(advice==MADV_POPULATE_READ);
    calls.push_back({advice,size_t(static_cast<char *>(p)-base),n});
    if (int(calls.size())==fail_at) {
        errno=EINVAL;
        return -1;
    }
    return 0;
}
extern "C" int __wrap_posix_madvise(void * p, size_t n, int advice) {
    calls.push_back({advice,size_t(static_cast<char *>(p)-base),n});
    return fail_advice ? EIO : 0;
}

int main() {
    FILE * f=std::tmpfile();
    assert(f && ftruncate(fileno(f),bytes)==0);
    assert(pwrite(fileno(f),"Z",1,bytes-1)==1);
    {
        llama_file file(f);
        auto check=[&](const char * env, size_t prefetch, bool numa, int failure, bool fail_hint,
                       int expected, std::initializer_list<Call> sequence) {
            const char * key="TURINGSERVE_BOUNDED_PREFAULT";
            assert((env ? setenv(key,env,1) : unsetenv(key))==0);
            calls.clear();
            base=nullptr;
            fail_at=failure;
            fail_advice=fail_hint;
            llama_mmap mapping(&file,prefetch,numa);
            assert(mapping.addr()==base && mapping.size()==bytes && flags==expected);
            assert(base[0]==0 && base[bytes-1]=='Z');
            assert(calls.size()==sequence.size());
            size_t i=0;
            for (auto c : sequence) {
                auto actual=calls[i++];
                assert(actual.advice==c.advice && actual.offset==c.offset && actual.length==c.length);
            }
        };
        const size_t all=size_t(-1);
        constexpr int plain=MAP_SHARED, eager=MAP_SHARED|MAP_POPULATE;
        constexpr int pop=MADV_POPULATE_READ, hint=POSIX_MADV_WILLNEED;
        const char * key = "TURINGSERVE_Q4_DEMAND_MAP";
        assert(unsetenv(key) == 0);
        assert(!qwen4_demand_map(LLM_ARCH_QWEN4EXP, true));
        for (auto invalid : {"", "0", "true", "01", "1 "}) {
            assert(setenv(key, invalid, 1) == 0);
            assert(!qwen4_demand_map(LLM_ARCH_QWEN4EXP, true));
        }
        assert(setenv(key, "1", 1) == 0);
        assert(!qwen4_demand_map(LLM_ARCH_QWEN4EXP, false));
        assert(!qwen4_demand_map(LLM_ARCH_LLAMA, true));
        const bool demand = qwen4_demand_map(LLM_ARCH_QWEN4EXP, true);
        assert(demand);
        for (auto bounded : {static_cast<const char *>(nullptr), "1"}) {
            check(bounded, demand ? 0 : bytes, false, 0, false, plain, {});
        }
        assert(unsetenv(key) == 0);
        check(nullptr,all,false,0,false,eager,{{hint,0,bytes}});
        check("true",17,false,0,false,eager,{{hint,0,17}});
        check("1",0,false,0,false,plain,{});
        check("1",all,true,0,false,plain,{{POSIX_MADV_RANDOM,0,bytes}});
        check("1",all,false,0,false,plain,{{pop,0,chunk},{pop,chunk,chunk},{pop,2*chunk,37}});
        check("1",chunk+1,false,0,false,plain,{{pop,0,chunk},{pop,chunk,1}});
        check("1",chunk,false,0,false,plain,{{pop,0,chunk}});
        check("1",all,false,2,false,plain,{{pop,0,chunk},{pop,chunk,chunk},
                                            {hint,chunk,chunk},{hint,2*chunk,37}});
        check("1",all,false,1,true,plain,{{pop,0,chunk},{hint,0,chunk}});
    }
    fclose(f);
}
