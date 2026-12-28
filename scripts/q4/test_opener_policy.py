"""Exercise the server's checkpoint predicates on synthetic token sequences, without a model."""
import subprocess
import tempfile
import unittest
from pathlib import Path


class OpenerPolicy(unittest.TestCase):
    def test_placement_and_reuse(self):
        source = (Path(__file__).resolve().parents[2]/"tools/server/server-context.cpp").read_text()
        def section(start, end):
            i = source.index(start)
            return source[i:source.index(end, i)]

        boundary = section("    int32_t opener_boundary(", "    void try_create_post_prefill_checkpoint")
        usable = section("    bool is_checkpoint_usable(", "    // Compute the lossless")
        lookup = section("const bool allow_exact_tail = (n_swa == 0 && n_past", ";")
        skip = section("if (slot.opener_saved &&", "        // If we already placed")
        saved = section("slot.opener_saved = opener > 0", ";")
        self.assertIn("slot.opener_saved = false;", section("slot.n_prompt_tokens_cache = n_past;", "slot.prompt.tokens.keep_first(n_past)"))
        fixture = r"""
#include <algorithm>
#include <cassert>
#include <cstdint>
#include <vector>
using llama_pos = int;
enum {SERVER_TASK_TYPE_COMPLETION, COMMON_CONTEXT_SEQ_RM_TYPE_FULL, COMMON_CONTEXT_SEQ_RM_TYPE_RS};
struct common_prompt_checkpoint { int pos_min, pos_max, n_tokens; };
struct Tokens { bool media=false; bool has_media() const {return media;} };
struct Task {
    struct { bool shared_prefix_opener=false, cache_prompt=true; int n_before_user=13, n_before_gen_think=-1; } params;
    int type=0, len=570;
    int n_tokens() const { return len; }
    Tokens tokens;
};
struct server_slot {
    Task *task;
    struct { Tokens tokens; std::vector<common_prompt_checkpoint> checkpoints; } prompt;
    bool opener_saved=false;
};
struct Server {
    struct { int n_ctx_checkpoints=2, checkpoint_min_step=256; } params_base;
    int ctx_tgt=0, n_swa=0, n_swa_sink=0, ctx_tgt_seq_rm_type=COMMON_CONTEXT_SEQ_RM_TYPE_RS;
    int llama_n_batch(int) const {return 128;}
    int llama_n_ubatch(int) const {return 128;}
    bool server_swa_sink_checkpoint_usable(int,int,int,int,int) const { std::abort(); }
""" + boundary + usable + """
    bool exact_tail(const server_slot & slot, int n_past) const {
        """ + lookup + """;
        return allow_exact_tail;
    }
    bool save_end(server_slot & slot) {
        """ + skip.replace("return;", "return false;") + """
        return true;
    }
    void mark(server_slot & slot, int opener, int n_tokens_start) {
        """ + saved + """;
    }
};
int main() {
    Task t;
    Server c;
    server_slot s{&t,{}};
    assert(c.opener_boundary(s)==-1);
    t.params.shared_prefix_opener=true;
    // Isolate each exclusion from an otherwise eligible request. No restore
    // length follows from ineligibility alone.
    assert(c.opener_boundary(s)==442);
    t.tokens.media=true; assert(c.opener_boundary(s)==-1); t.tokens.media=false;
    s.prompt.tokens.media=true; assert(c.opener_boundary(s)==-1); s.prompt.tokens.media=false;
    c.n_swa=128; assert(c.opener_boundary(s)==-1); c.n_swa=0;
    t.params.n_before_gen_think=566; assert(c.opener_boundary(s)==-1); t.params.n_before_gen_think=-1;
    t.params.cache_prompt=false; assert(c.opener_boundary(s)==-1); t.params.cache_prompt=true;
    c.params_base.n_ctx_checkpoints=1; assert(c.opener_boundary(s)==-1); c.params_base.n_ctx_checkpoints=2;
    assert(c.opener_boundary(s)==442);
    for (int len : {218,397,398,570,571,572,922}) {
        t.len=len;
        std::vector<int> opener(len,1);
        auto restore=[&](std::vector<int> request) {
            int lcp=std::mismatch(opener.begin(),opener.end(),request.begin(),request.end()).first-opener.begin();
            Task next;
            next.len=int(request.size());
            server_slot lookup_slot{&next,{}};
            bool exact=c.exact_tail(lookup_slot,lcp);
            for(auto it=s.prompt.checkpoints.rbegin();it!=s.prompt.checkpoints.rend();++it) {
                if(c.is_checkpoint_usable(*it,lcp,std::max(0,lcp-1),exact)) {
                    assert(it->n_tokens<=lcp);
                    return it->n_tokens;
                }
            }
            return 0;
        };
        // Immediate repeat, before any intervening turn can change the slots.
        // Model framing plus either a pre-tail checkpoint or a prompt-end save.
        for (bool hint : {false,true}) {
            t.params.shared_prefix_opener=hint;
            const int expected=hint && len>397 ? len-128 : -1;
            const int at=c.opener_boundary(s);
            assert(at==expected);
            s.prompt.checkpoints={{12,12,13}};
            c.mark(s,at,len-128);
            if (s.opener_saved) s.prompt.checkpoints.push_back({at-1,at-1,at});
            if (c.save_end(s)) s.prompt.checkpoints.push_back({len-1,len-1,len});
            assert(s.prompt.checkpoints.size()==2);
            assert(restore(opener)==(expected>0 ? expected : 13));
            if (len==218) {
                // R121: 90 does not clear framing + spacing (13 + 256).
                assert(!s.opener_saved);
                assert(s.prompt.checkpoints.front().n_tokens==13);
                assert(s.prompt.checkpoints.back().n_tokens==218);
                auto edit=opener;
                edit.back()=2;
                assert(restore(edit)==13);
            }
            if (len>=570) {
                const int boundary=len-128;
                for (int delta : {-1,0,1}) {
                    auto edit=opener;
                    edit[boundary+delta]=2;
                    assert(restore(edit)==(hint && delta>=0 ? boundary : 13));
                }
                // Divergence at the first generated token forces rollback.
                // This lookup does not model a matching live generated tail.
                auto rollback=opener;
                rollback.push_back(3);
                assert(restore(rollback)==(hint ? boundary : len));
            }
        }
        if (len<=398) continue;
        int target=c.opener_boundary(s);
        assert(target==len-128);
        s.prompt.checkpoints={{12,12,13},{target-1,target-1,target}};
        s.opener_saved=false;
        assert(c.save_end(s)); // matching preexisting checkpoint
        c.mark(s,target,target);
        assert(!c.save_end(s));
        assert(restore(opener)==target);
        auto changed=opener;
        changed.back()=2;
        assert(restore(changed)==target);
        changed[target]=2;
        assert(restore(changed)==target);
        changed[target-1]=2;
        assert(restore(changed)==13);
        auto appended=opener;
        appended.push_back(2);
        assert(restore(appended)==target);
        assert(restore(std::vector<int>(len,3))==0);
        // Simulate two checkpoint slots across a session, including eviction.
        // This fixture models recurrent rollback only, without live KV or logits.
        for (bool hint : {false,true}) {
            auto & points=s.prompt.checkpoints;
            points={{12,12,13}};
            auto save=[&](int n) {
                if(points.size()==2) points.erase(points.begin());
                points.push_back({n-1,n-1,n});
            };
            t.params.shared_prefix_opener=hint;
            int at=c.opener_boundary(s);
            c.mark(s,at,target);
            if(s.opener_saved) save(target);
            if(c.save_end(s)) save(len);
            assert(restore(appended)==(hint ? target : len));
            auto turn=[&](const std::vector<int> & request) {
                int n=restore(request);
                while(!points.empty() && points.back().pos_max>=n) points.pop_back();
                opener=request;
                t.params.shared_prefix_opener=false;
                s.opener_saved=false;
                assert(c.save_end(s));
                save(int(request.size()));
                return n;
            };
            auto question=opener;
            question.back()=7;
            assert(turn(question)==(hint ? target : 13));
            assert(turn(question)==(hint ? target : 13));
            auto extension=question;
            extension.push_back(9);
            assert(turn(extension)==len);
            assert(turn(std::vector<int>(len,3))==0);
            opener.assign(len,1);
        }
        t.params.shared_prefix_opener=true;
        c.mark(s,target,13);
        assert(c.save_end(s));
    }
}
"""
        with tempfile.TemporaryDirectory() as tmp:
            exe = Path(tmp)/"policy"
            subprocess.run(["c++", "-std=c++17", "-include", "cstdlib", "-x", "c++", "-", "-o", exe],
                           text=True, input=fixture, check=True)
            subprocess.run([exe], check=True)


if __name__ == "__main__":
    unittest.main()
