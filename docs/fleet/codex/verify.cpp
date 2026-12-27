// Single-slot target benchmark. Supply GGUF, continuation text and new binary logit file.
#include "llama.h"
#include "ggml-cpu.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <vector>
#include <stdexcept>
using Clock = std::chrono::steady_clock;
int main(int argc, char **argv) {
    if (argc!=4) return 2;
    std::ifstream in(argv[2]);
    std::string text(std::istreambuf_iterator<char>(in), {});
    if (text.empty()) return 2;
    llama_backend_init();
    auto mp=llama_model_default_params();
    llama_model_tensor_buft_override placement[] = {
        {R"(token_embd\.weight)",ggml_backend_cpu_buffer_type()},
        {R"(^blk\.[0-9]+\.ffn_(up|down|gate|gate_up)_exps\.weight$)",ggml_backend_cpu_buffer_type()},
        {nullptr,nullptr}
    };
    mp.tensor_buft_overrides=placement;
    mp.n_gpu_layers=999;
    mp.use_extra_bufts=false;
    auto model=llama_model_load_from_file(argv[1],mp);
    if (!model) return 3;
    auto cp=llama_context_default_params();
    cp.n_ctx=2048;
    cp.n_batch=cp.n_ubatch=128;
    cp.n_threads=cp.n_threads_batch=6;
    cp.flash_attn_type=LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.type_k=cp.type_v=GGML_TYPE_Q8_0;
    auto ctx=llama_init_from_model(model,cp);
    if (!ctx) return 4;
    auto vocab=llama_model_get_vocab(model);
    std::vector<llama_token> toks(text.size()+10);
    int n=llama_tokenize(vocab,text.data(),text.size(),toks.data(),toks.size(),true,false);
    if(n<512) return 5;
    auto out=std::fopen(argv[3],"wbx");
    if (!out) return 6;
    std::vector<int8_t> flags(128,1);
    auto decode=[&](int start,int width,bool all) {
        auto batch=llama_batch_get_one(toks.data()+start,width);
        if(all) batch.logits=flags.data();
        auto t=Clock::now();
        if(llama_decode(ctx,batch)) throw std::runtime_error("decode failed");
        llama_synchronize(ctx);
        return std::chrono::duration<double,std::milli>(Clock::now()-t).count();
    };
    // Continuous teacher forcing avoids replaying an identical, cache-hot prefix.
    // Rotate widths across rounds to reduce order bias. Every row needs logits.
    std::puts("round,position,width,ms");
    int widths[]={8,4,2,1,6,3};
    for(int r=0;r<3;++r) {
        llama_memory_clear(llama_get_memory(ctx),true);
        int pos=0;
        const int prefix=48+128*r;
        while(pos<prefix) {
            int count=std::min(128,prefix-pos);
            decode(pos,count,false);
            pos+=count;
        }
        for(int i=0;i<30;++i) {
            int width=widths[(i+r)%6];
            double ms=decode(pos,width,true);
            std::printf("%d,%d,%d,%.6f\n",r,pos,width,ms);
            std::fflush(stdout);
            size_t size=llama_vocab_n_tokens(vocab);
            for(int j=0;j<width;++j) {
                auto logits=llama_get_logits_ith(ctx,j);
                if(!logits) return 7;
                for(size_t k=0;k<size;++k) if(!std::isfinite(logits[k])) return 8;
                if(std::fwrite(logits,sizeof(float),size,out)!=size) return 9;
            }
            pos+=width;
        }
    }
    if(std::fclose(out)) return 10;
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
}
