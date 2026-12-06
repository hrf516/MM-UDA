"""Download only small configuration/processor assets for tests/smoke.py."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
from urllib.request import urlopen

# Fixed upstream revisions make processor and BGE remote-code behavior reproducible.
SOURCES = [
    ('Omni', 'Tevatron/OmniEmbed-v0.1', 'fa8be315e74d07f563b07c0d053525de6dc7eda8'),
    ('Omni', 'Tevatron/Qwen2.5-Omni-7B-Thinker', '8876e9bc7e6af2ecbdfb14e0416e2c1105f0f7bb'),
    ('GME', 'Alibaba-NLP/gme-Qwen2-VL-7B-Instruct', 'e54cb53a76dba4895a7a2f88fc8021f3679ed4f1'),
    ('BGE', 'BAAI/BGE-VL-MLLM-S2', '20137e245f277e7eca277bbb436ce7d632a16406'),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    manifest = []
    for backend, model, revision in SOURCES:
        with urlopen(f'https://huggingface.co/api/models/{model}/revision/{revision}', timeout=45) as response:
            info = json.load(response)
        folder = args.output / backend
        folder.mkdir(parents=True, exist_ok=True)
        files = [x['rfilename'] for x in info['siblings']
                 if '/' not in x['rfilename']
                 and (x['rfilename'].endswith(('.json', '.model', '.jinja'))
                      or x['rfilename'] in ('merges.txt', 'vocab.txt')
                      or (backend == 'BGE' and x['rfilename'].endswith('.py')))
                 and not x['rfilename'].endswith('.index.json')]

        def download(name):
            with urlopen(f'https://huggingface.co/{model}/resolve/{revision}/{name}', timeout=90) as response:
                data = response.read()
            (folder / name).write_bytes(data)
            return name, len(data)

        with ThreadPoolExecutor(max_workers=3) as pool:
            sizes = dict(pool.map(download, files))
        manifest.append({'backend': backend, 'model': model, 'revision': revision, 'files': sizes})
        print(backend, model, sum(sizes.values()), 'bytes; no pretrained weights', flush=True)
    (args.output / 'manifest.json').write_text(json.dumps(manifest, indent=2))


if __name__ == '__main__':
    main()
