"""Command-line entry point. Heavy inference imports occur only after preflight."""
import argparse
from dataclasses import asdict
import hashlib
from importlib.metadata import version, PackageNotFoundError
import json
from pathlib import Path
import platform

from .experiment import METHODS, execute, load_questions, sha256_file
from .prompts import PROMPT_VERSION, SYSTEM_PROMPT
from .prereg import load_frozen
from .qwen import QwenBackend, QwenSettings


def hardware():
    """GPU/driver/CUDA inventory for run.json. Values are stable across a resumed run."""
    import subprocess
    info = dict(nvidia_smi=None, torch_cuda=None, device_name=None)
    try:
        info['nvidia_smi'] = subprocess.run(
            ['nvidia-smi', '--query-gpu=name,driver_version,memory.total', '--format=csv,noheader'],
            capture_output=True, text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        pass
    try:
        import torch
        info['torch_cuda'] = torch.version.cuda
        if torch.cuda.is_available():
            info['device_name'] = torch.cuda.get_device_name(0)
    except Exception:
        pass
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description='Run frozen-Qwen video QA with saved evidence and failures.')
    parser.add_argument('--manifest', required=True, help='JSON array; relative video paths resolve beside it')
    parser.add_argument('--settings', required=True, help='QwenSettings JSON, including immutable revisions')
    parser.add_argument('--output', required=True, help='new output directory; existing paths are refused')
    parser.add_argument('--run-id', required=True)
    parser.add_argument('--methods', nargs='+', choices=METHODS, default=['Uniform-24', 'Adaptive-24'])
    parser.add_argument('--allow-download', action='store_true', help='permit Hugging Face weight downloads')
    parser.add_argument('--resume', action='store_true',
                        help='continue an interrupted run in --output (refused unless run.json is identical)')
    parser.add_argument('--clip-revision', help='40-character commit of openai/clip-vit-base-patch32 (CLIP-C2F-24)')
    parser.add_argument('--prereg', help='frozen config JSON; abort unless complete and matching this run')
    parser.add_argument('--validate-only', action='store_true', help='preflight without loading models or writing files')
    args = parser.parse_args(argv)
    questions = load_questions(args.manifest)
    settings = QwenSettings(**json.loads(Path(args.settings).read_text(encoding='utf-8')))
    if not args.run_id.strip() or len(set(args.methods)) != len(args.methods):
        parser.error('run ID must be nonempty and methods must be unique')
    if Path(args.output).exists() and not args.resume:
        parser.error('output directory already exists; use a new path or --resume')
    if args.resume and not Path(args.output).exists():
        parser.error('--resume needs an existing output directory')
    if 'CLIP-C2F-24' in args.methods and not args.clip_revision:
        parser.error('CLIP-C2F-24 requires --clip-revision')
    manifest_sha256 = sha256_file(args.manifest)
    frozen = None
    if args.prereg:
        try:
            frozen = load_frozen(args.prereg, settings=settings, manifest_sha256=manifest_sha256,
                                 clip_revision=args.clip_revision)
        except ValueError as exc:
            parser.error(str(exc))
    if args.validate_only:
        print(json.dumps(dict(questions=len(questions), methods=args.methods,
                              model=QwenBackend.MODEL_ID, settings=asdict(settings))))
        return 0
    packages = {}
    for name in ('torch', 'transformers', 'accelerate', 'av', 'Pillow'):
        try:
            packages[name] = version(name)
        except PackageNotFoundError:
            packages[name] = None
    # Hash implementation files as well as manifests to make each run inspectable.
    source = Path(__file__).parent
    provenance = dict(model=QwenBackend.MODEL_ID, settings=asdict(settings),
        prompt_version=PROMPT_VERSION,
        system_prompt_sha256=hashlib.sha256(SYSTEM_PROMPT.encode()).hexdigest(),
        manifest_sha256=manifest_sha256, packages=packages,
        clip_revision=args.clip_revision,
        prereg_sha256=sha256_file(args.prereg) if args.prereg else None,
        python=platform.python_version(), platform=platform.platform(), hardware=hardware(),
        source_sha256={p.name: sha256_file(p) for p in sorted(source.glob('*.py'))})
    backend = QwenBackend.load(settings, local_files_only=not args.allow_download)
    encode_images = None
    if 'CLIP-C2F-24' in args.methods:
        from .clip import ClipEncoder
        encode_images = ClipEncoder.load(args.clip_revision, settings.device,
                                         local_files_only=not args.allow_download)
    counts = execute(questions, backend, args.output, run_id=args.run_id,
                     methods=args.methods, provenance=provenance,
                     encode_images=encode_images, resume=args.resume)
    print(json.dumps(counts))
    return 1 if counts['failed'] else 0


if __name__ == '__main__':
    raise SystemExit(main())
