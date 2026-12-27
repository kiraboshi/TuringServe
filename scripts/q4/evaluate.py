"""Local-only Qwen4 calibration prompts and paired teacher-forced quality checks."""
import argparse
import json
import os
import time
from urllib.request import Request, urlopen

TOPICS = [
    'gardening in windy coastal regions', 'how museum curators protect fragile artifacts',
    'a wandering traveler in a mountain village', 'how to repair a squeaky bicycle',
    'designing a beginner watercolor lesson', 'rainfall and seasons in the tropics',
    'the history of mail delivery', 'a dialogue between two chefs about soup',
]
PASSAGE = ('During the night a train left the station and slowly crossed the river. '
           'The passengers watched the lights disappear behind them. By dawn the hills '
           'were covered in snow. The conductor checked the tickets and quietly closed the door.')
TASKS = [
    ('code', 'What does Python print? print(sum(i*i for i in range(5)))', '30'),
    ('code', 'What does Python print? print("planet"[1:5:2])', 'ln'),
    ('math', 'There are 9 crates of 7 apples. If 18 apples are sold, how many remain?', '45'),
    ('math', 'If all rooks are birds and no birds are stones, can a rook be a stone? Reply yes or no.', 'no'),
    ('format', 'Output only the word sapphire in uppercase.', 'SAPPHIRE'),
    ('format', 'Return only the numbers 8 1 6 sorted ascending, separated by commas with no spaces.', '1,6,8'),
]
MODEL = 'Qwen4-35B-A3B'


def call(path, **payload):
    headers = {'Content-Type': 'application/json'}
    if os.getenv('TURINGSERVE_API_KEY'):
        headers['Authorization'] = 'Bearer ' + os.environ['TURINGSERVE_API_KEY']
    req = Request('http://127.0.0.1:1236/' + path, json.dumps(payload).encode(), headers)
    with urlopen(req, timeout=180) as response:
        return json.load(response)


def chat(prompt, limit):
    return call('v1/chat/completions', model=MODEL, messages=[dict(role='user', content=prompt)],
                temperature=0, max_tokens=limit, cache_prompt=False, seed=42)


def quality():
    tokens = call('tokenize', content=PASSAGE, add_special=True)['tokens']
    out = []
    for i in range(5, len(tokens)):
        # Force the next input token, but read the original pre-sampling logprob.
        a = call('v1/completions', model=MODEL, prompt=tokens[:i], max_tokens=1,
                 cache_prompt=True, logprobs=1, temperature=0,
                 logit_bias={str(tokens[i]): 100}, post_sampling_probs=False)
        if i == 5:
            continue
        if a['timings']['prompt_n'] != 1 or a['timings']['cache_n'] != i-1:
            raise RuntimeError('Prefix was recomputed instead of using single-token decode')
        p = a['choices'][0]['logprobs']['content'][0]
        if p['id'] != tokens[i]:
            raise RuntimeError('Failed to force reference token')
        out.append([tokens[i], p['top_logprobs'][0]['id'], -p['logprob']])
    answers = []
    for group, q, ans in TASKS:
        v = chat(q+' Give only the answer without explanation or markdown.', 12)
        actual = v['choices'][0]['message']['content'].strip()
        correct = actual == ans or (group == 'math' and actual.lower().rstrip('.') == ans)
        answers.append([group, ans, actual, correct])
    return dict(tokens=out, answers=answers)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['capture', 'quality'])
    if parser.parse_args().mode == 'capture':
        for topic in TOPICS:
            result = chat('Write a thoughtful 300 word article about '+topic, 144)
            print(json.dumps(result['timings']), flush=True)
            time.sleep(3)
    else:
        print(json.dumps(quality()))
