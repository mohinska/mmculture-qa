"""Task 1 (image + spoken question): transcribe the audio with Whisper and write asr/.

Quick check:  python scripts/run_asr.py --split dev          (200 ids, the --n default)
Full split:   python scripts/run_asr.py --split dev --n 0
Names prompt (own file):
    python scripts/run_asr.py --initial-prompt "Petra, Souq Waqif" --tag whisper-large-v3-turbo+names
Noisy or faster audio (own file; clips go to asr/<name>_audio/):
    python scripts/run_asr.py --augment noise10 --tag whisper-large-v3-turbo+noise10
Resumable: rows already in the asr file are skipped.
"""

import argparse

from mmcqa.t1_speech.speech import AUGMENTS, DEFAULT_ASR, asr_summary, default_backend, run_asr, wer_refs

ap = argparse.ArgumentParser()
ap.add_argument("--model", default=DEFAULT_ASR, help="key of ASR_MODELS in speech.py")
ap.add_argument("--split", default="dev")
ap.add_argument("--n", type=int, default=200, help="subset size (seed --seed); 0 = full split")
ap.add_argument("--seed", type=int, default=0, help="subset seed (0 = same ids as the T2_Text runs)")
ap.add_argument("--backend", default=None, choices=["mlx", "ct2", "hf"], help="default: auto")
ap.add_argument("--initial-prompt", default=None, help="context text for the decoder (mlx / ct2 only)")
ap.add_argument("--augment", default=None, choices=list(AUGMENTS), help="perturb the audio first (see AUGMENTS)")
ap.add_argument("--tag", default=None, help="output name instead of --model; needed with --initial-prompt, --augment")
ap.add_argument("--batch-size", type=int, default=16)
args = ap.parse_args()

print("backend:", args.backend or default_backend())
path = run_asr(
    args.split,
    model=args.model,
    n=args.n or None,
    seed=args.seed,
    backend=args.backend,
    initial_prompt=args.initial_prompt,
    tag=args.tag,
    batch_size=args.batch_size,
    augment=args.augment,
)
if wer_refs(args.split):  # WER is our own analysis; splits without text questions get none
    print(asr_summary(path, args.split))
