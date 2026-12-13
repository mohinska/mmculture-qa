"""Upload or download run outputs and LoRA adapters: your public Hugging Face repos (src/mmcqa/common/hub.py).

Needs HF_TOKEN and the runs repos in .env, or as Kaggle / Colab secrets: HF_RUNS_REPO_TASK1 and HF_RUNS_REPO_TASK2
(e.g. <HF user>/mmcqa-runs; HF_RUNS_REPO alone works for both). `push` sends each file to the repo of its task
(t1_* preds and asr/ to Task 1, t2_* preds and index/ to Task 2), `pull` reads from both.

    python scripts/hub_sync.py push preds/t2_text_dev_en_X_Y.jsonl   # the preds file + its .meta.json, .scores.jsonl
    python scripts/hub_sync.py push preds asr                        # every file in these folders
    python scripts/hub_sync.py pull                                  # all of preds/ and asr/ from the Hub
    python scripts/hub_sync.py pull "preds/t2_text_dev_*" "index/*"  # only these files
    python scripts/hub_sync.py push-adapter lora_r16_n10000           # models/<name>/ -> <owner>/mmcqa-<name>
    python scripts/hub_sync.py pull-adapter lora_r16_n10000           # <owner>/mmcqa-<name> -> models/<name>/

Paths are relative to MMCQA_OUT (the repo folder by default, /kaggle/working on Kaggle). A push that would replace a
Hub jsonl file by one with fewer ids stops (pull first, or --force); older versions stay in the repo history.
"""

import argparse

from mmcqa.common import hub
from mmcqa.common.data import OUT

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
sub = ap.add_subparsers(dest="command", required=True)
push = sub.add_parser("push", help="upload files or folders under preds/, asr/, index/")
push.add_argument("paths", nargs="+", help="relative to MMCQA_OUT, e.g. preds/<file>.jsonl or preds")
push.add_argument("-m", "--message", help="commit message (default: the run names)")
push.add_argument("--force", action="store_true", help="replace Hub jsonl files even if they have more ids")
pull = sub.add_parser("pull", help="download from the runs repo into MMCQA_OUT")
pull.add_argument("patterns", nargs="*", default=list(hub.DEFAULT_PULL), help="default: preds/* asr/*")
for command in ("push-adapter", "pull-adapter"):
    sub.add_parser(command, help=f"{command.split('-')[0]} models/<name>/").add_argument("name")
args = ap.parse_args()

if args.command == "push":
    print(hub.push([OUT / p for p in args.paths], args.message, args.force))
elif args.command == "pull":
    hub.pull(args.patterns)
    print(f"{', '.join(args.patterns)} from {', '.join(hub.pull_repos())} -> {OUT}")
elif args.command == "push-adapter":
    print(hub.push_adapter(args.name))
else:
    print(f"{hub.adapter_repo(args.name)} -> {hub.pull_adapter(args.name)}")
