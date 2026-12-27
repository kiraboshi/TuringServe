"""Replay recorded text at fixed prefix lengths on a single-slot local Qwen4 server."""
import argparse
import csv
import sys
from pathlib import Path
from evaluate import call, MODEL


def replay(tokens, output):
    for length in (48, 384):
        for width in (1, 2, 4, 6, 8):
            payload = dict(model=MODEL, max_tokens=1, temperature=0, seed=42)
            # Rebuild the same prefix at each width so recurrent state is comparable.
            prefix = tokens[:length]
            call('v1/completions', prompt=prefix, cache_prompt=False, **payload)
            result = call('v1/completions', prompt=tokens[:length+width], cache_prompt=True, **payload)
            t = result['timings']
            if result['model'] != MODEL or t['cache_n'] != length or t['prompt_n'] != width:
                raise RuntimeError(f'Unexpected model, cache length or batch width: {t}')
            output.writerow([length, width, t['prompt_ms'], 1000 * width / t['prompt_ms'],
                             result['choices'][0]['text']])
            sys.stdout.flush()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('continuation', type=Path)
    text = parser.parse_args().continuation.read_text()
    tokens = call('tokenize', content=text, add_special=True)['tokens']
    if len(tokens) < 392:
        raise ValueError('Supply at least 392 tokens')
    writer = csv.writer(sys.stdout)
    writer.writerow(['context', 'width', 'target_ms', 'ideal_tok_s', 'next_text'])
    replay(tokens, writer)
