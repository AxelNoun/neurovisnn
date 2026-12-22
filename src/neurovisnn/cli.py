"""Command line of Neurovisnn.

Output is plain ASCII on purpose: it must print on any Windows console.
"""

from __future__ import annotations

import argparse
import importlib
import platform
import sys
from collections.abc import Sequence
from pathlib import Path

from neurovisnn import __version__
from neurovisnn.core import notation, registry
from neurovisnn.core.errors import MissingExtra
from neurovisnn.core.model import ModelError
from neurovisnn.core.propose import apply_suggestion, find_suggestion, layout_variants
from neurovisnn.core.questions import keys_in_file, open_questions
from neurovisnn.core.scene import GROUPINGS, NARRATIVES, SceneError, load_scene, save_scene

__all__ = ["main"]


def _cmd_modules(_: argparse.Namespace) -> int:
    modules, problems = registry.discover()
    if not modules:
        print("No module found. Is the package installed? Try: pip install -e .")
    for spec in modules.values():
        print(f"{spec.name}  [{spec.status}]")
        print(f"  question : {spec.question}")
        print(f"  needs    : {', '.join(spec.requires)}")
        for q in spec.quantities:
            mark = "validated" if q.validated else "NOT validated"
            print(f"  quantity : {q.name} ({q.unit}) - {mark}")
    for problem in problems:
        print(f"warning: {problem}")
    return 0 if modules else 1


def _cmd_legend(args: argparse.Namespace) -> int:
    path = Path(args.output)
    path.parent.mkdir(parents=True, exist_ok=True)
    svg = notation.legend_svg()
    if path.suffix.lower() == ".png":
        from neurovisnn.core import render

        path.write_bytes(render.rasterize(svg))
    else:
        path.write_text(svg, encoding="utf-8")
    print(f"legend written to {path}")
    return 0


def _cmd_inspect(args: argparse.Namespace) -> int:
    from neurovisnn.core.draw import diagram_svg
    from neurovisnn.core.layout import flow_layout
    from neurovisnn.io import nir_adapter

    network = nir_adapter.load(args.file, refine_kinds=not args.raw_kinds)
    print(
        f"network '{network.name}': {len(network.populations)} populations, "
        f"{len(network.projections)} projections"
    )
    for pop in network.populations.values():
        print(f"  population {pop.id}: {pop.size} unit(s), {pop.kind}")
    for proj in network.projections:
        weight = "n/a" if proj.weight is None else f"{proj.weight:.4g}"
        via = f" via {proj.annotation}" if proj.annotation else ""
        print(f"  projection {proj.source} -> {proj.target}: {proj.sign}, mean |w| = {weight}{via}")
    modules, _ = registry.discover()
    available = {"network", "weights"}
    for spec in modules.values():
        if registry.applicable(spec, available):
            print(f"  module '{spec.name}' can run on this file alone")
        else:
            missing = sorted(set(spec.requires) - available)
            print(f"  module '{spec.name}' also needs: {', '.join(missing)}")
    if args.output:
        svg = diagram_svg(network, flow_layout(network, 1920, 1080), title=network.name)
        Path(args.output).write_text(svg, encoding="utf-8")
        print(f"diagram written to {args.output}")
    return 0


def _apply(args: argparse.Namespace) -> int:
    """Write a new scene file: the one given, with one suggestion applied."""
    if not (args.scene and args.apply and args.output):
        raise SceneError(
            "to apply a suggestion give the three of them: "
            "--scene FILE --apply VARIANT[.NUMBER] -o NEW_FILE"
        )
    suggestion = find_suggestion(args.apply)
    scene, changed = apply_suggestion(load_scene(args.scene), suggestion)
    save_scene(scene, args.output)
    print(f"suggestion {args.apply}: {suggestion.text}")
    for key, (before, after) in changed.items():
        print(f"  {key}: {before!r} -> {after!r}")
    if not changed:
        print("  nothing to change: the scene had these values already")
    print(f"scene written to {args.output}; {args.scene} is left as it was")
    return 0


def _cmd_propose(args: argparse.Namespace) -> int:
    if args.scene or args.apply or args.output:
        return _apply(args)
    print("Layouts")
    for variant in layout_variants():
        state = "available" if variant.implemented else "planned, not implemented yet"
        print(f"  {variant.id}: {variant.title}  [{state}]")
        print(f"    shows: {variant.shows}")
        print(f"    hides: {variant.hides}")
        for number, suggestion in enumerate(variant.suggestions, start=1):
            patch = ", ".join(f"{k} = {v!r}" for k, v in suggestion.patch.items())
            print(f"    suggestion {variant.id}.{number}: {suggestion.text}  ->  {patch}")
    print("Narratives")
    for key, text in NARRATIVES.items():
        print(f"  {key}: {text}")
    print("Groupings")
    for key, text in GROUPINGS.items():
        print(f"  {key}: {text}")
    return 0


def _cmd_scene(args: argparse.Namespace) -> int:
    scene = load_scene(args.file)
    print(f"scene '{scene.title or args.file}' is valid ({scene.status})")
    questions = open_questions(scene, keys_in_file(args.file))
    if questions:
        print(f"{len(questions)} question(s) this file does not answer; the default is used:")
    for question in questions:
        print(f"  {question.text}")
        print(f"    why it matters: {question.why}")
        for key in question.keys:
            value = getattr(scene, key)
            print(f"    answer with the key {key} (now {value!r})")
    return 0


_PAGE_HELP = "also write page.html: the frames as SVG, with a timeline"


def _cmd_demo(args: argparse.Namespace) -> int:
    from neurovisnn import demo
    from neurovisnn.core.pipeline import render_all

    scene = load_scene(args.scene) if args.scene else demo.demo_scene()
    if args.narrative:
        scene.narrative = args.narrative
    if scene.narrative in ("R2", "R3"):
        recording, design = demo.demo_conditions(scene.narrative)
        if not scene.conditions:
            scene.conditions = list(dict.fromkeys(design.conditions))
    else:
        recording, design = demo.demo_recording(), demo.demo_design()
        if scene.narrative == "R4" and not scene.routes:
            scene.routes = [list(route) for route in demo.ROUTES]
    result = render_all(
        demo.demo_network(),
        recording,
        design,
        scene,
        args.output,
        footer=demo.FOOTER,
        video=not args.no_video,
        still_at_ms=300.0,
        page=args.page,
    )
    if result.audit_problems:
        print("AUDIT FAILED, nothing was rendered:")
        for problem in result.audit_problems:
            print(f"  - {problem}")
        return 1
    print("audit: rates recounted from spikes, pass")
    for name in result.files.values():
        print(f"wrote {Path(args.output) / name}")
    if result.frames_sha256:
        print(f"{result.n_frames} frames, sha256 of frames: {result.frames_sha256}")
    return 0


def _cmd_render_training(args: argparse.Namespace) -> int:
    from neurovisnn.core.scene import Scene
    from neurovisnn.io import nir_adapter
    from neurovisnn.modules.train.log import load_training_log
    from neurovisnn.modules.train.narrative import render_training

    try:
        log = load_training_log(args.log)
        marks: dict[str, int] = {}
        for item in args.mark:
            label, sep, epoch = item.partition("=")
            if not (sep and label and epoch.lstrip("-").isdigit()):
                raise ValueError(f"--mark expects LABEL=EPOCH, for instance kept=112; got '{item}'")
            marks[label] = int(epoch)
        population = args.population
        if population is None:
            if len(log.spike_fraction) != 1:
                raise ValueError(
                    f"the log holds spike fractions for {sorted(log.spike_fraction)}: "
                    "choose one with --population"
                )
            population = next(iter(log.spike_fraction))
        scene = load_scene(args.scene) if args.scene else Scene(title=args.title, narrative="R5")
        network = nir_adapter.load(args.network, refine_kinds=not args.raw_kinds)
        result = render_training(
            network,
            log,
            scene,
            args.output,
            population=population,
            accuracies=tuple(args.accuracy),
            marks=marks,
            frames_per_epoch=args.frames_per_epoch,
            footer=args.footer,
            video=not args.no_video,
            page=args.page,
            still_at_epoch=args.still_at_epoch,
            extra_numbers={
                "log_file": Path(args.log).name,
                "network_file": Path(args.network).name,
            },
        )
    except (MissingExtra, ModelError, SceneError, NotImplementedError, FileNotFoundError):
        raise
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    if result.audit_problems:
        print("AUDIT FAILED, nothing was rendered:")
        for problem in result.audit_problems:
            print(f"  - {problem}")
        return 1
    print("audit: series recounted from the spike fractions, pass")
    for name in result.files.values():
        print(f"wrote {Path(args.output) / name}")
    if result.frames_sha256:
        print(f"{result.n_frames} frames, sha256 of frames: {result.frames_sha256}")
    return 0


def _cmd_doctor(_: argparse.Namespace) -> int:
    """Check the installation. Exit code 1 only when the core is broken."""
    ok = True
    print(f"neurovisnn {__version__}")
    print(f"python     {sys.version.split()[0]} on {platform.platform()}")

    def version_of(module: str) -> str | None:
        try:
            mod = importlib.import_module(module)
        except Exception:
            return None
        return str(getattr(mod, "__version__", "installed"))

    numpy_version = version_of("numpy")
    print(f"[{'ok' if numpy_version else 'FAIL'}] numpy {numpy_version or 'missing'}")
    ok &= numpy_version is not None

    modules, problems = registry.discover()
    expected = {"train", "circuit"} <= set(modules)
    print(f"[{'ok' if expected else 'FAIL'}] modules found: {', '.join(modules) or 'none'}")
    ok &= expected
    for problem in problems:
        print(f"[warn] {problem}")

    try:
        from neurovisnn.core import render

        render.font_files()
        print("[ok] bundled fonts")
    except Exception as exc:
        print(f"[FAIL] bundled fonts: {exc}")
        return 1

    for module, extra in (("nir", "nir"), ("h5py", "nir")):
        found = version_of(module)
        hint = f'missing (pip install "neurovisnn[{extra}]")'
        print(f"[{'ok' if found else 'skip'}] {module} {found or hint}")

    try:
        svg = notation.legend_svg()
        first, second = render.rasterize(svg), render.rasterize(svg)
        same = first == second
        print(f"[{'ok' if same else 'FAIL'}] raster: two renders identical: {same}")
        print(f"       legend raster sha256: {render.sha256_of([first])}")
        print("       (compare this value between machines to check cross-platform identity)")
        ok &= same
        h264 = render.has_h264()
        print(f"[{'ok' if h264 else 'FAIL'}] ffmpeg with libx264")
        ok &= h264
    except MissingExtra as exc:
        print(f"[skip] video: {exc}")

    print("all good" if ok else "some checks failed")
    return 0 if ok else 1


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="neurovisnn",
        description="Audited circuit animations for spiking neural networks.",
    )
    parser.add_argument("--version", action="version", version=f"neurovisnn {__version__}")
    sub = parser.add_subparsers(dest="command", required=True)

    sub.add_parser("modules", help="list the installed modules").set_defaults(run=_cmd_modules)

    legend = sub.add_parser("legend", help="write the legend of the notation (.svg or .png)")
    legend.add_argument("-o", "--output", default="legend.svg")
    legend.set_defaults(run=_cmd_legend)

    inspect = sub.add_parser("inspect", help="read a .nir file and say what can be done with it")
    inspect.add_argument("file")
    inspect.add_argument("-o", "--output", help="also write the diagram to this .svg file")
    inspect.add_argument("--raw-kinds", action="store_true", help="do not infer E/I from weights")
    inspect.set_defaults(run=_cmd_inspect)

    propose = sub.add_parser(
        "propose",
        help="list layouts, narratives and groupings, or apply a suggestion to a scene file",
    )
    propose.add_argument("--scene", help="scene file to start from (it is not modified)")
    propose.add_argument(
        "--apply", metavar="VARIANT[.NUMBER]", help="variant or suggestion, as listed"
    )
    propose.add_argument("-o", "--output", help="new scene file to write")
    propose.set_defaults(run=_cmd_propose)

    scene = sub.add_parser(
        "scene", help="validate a scene file and list the questions it leaves open"
    )
    scene.add_argument("file")
    scene.set_defaults(run=_cmd_scene)

    demo = sub.add_parser("demo", help="render the synthetic demo")
    demo.add_argument("-o", "--output", default="out/demo")
    demo.add_argument("--scene", help="scene file to use instead of the default")
    demo.add_argument(
        "--narrative",
        choices=("R1", "R2", "R3", "R4"),
        help="R2: two made-up conditions side by side; R3: three; R4: one route at a time "
        "(default: that of the scene)",
    )
    demo.add_argument("--no-video", action="store_true", help="write the SVG and JSON only")
    demo.add_argument("--page", action="store_true", help=_PAGE_HELP)
    demo.set_defaults(run=_cmd_demo)

    training = sub.add_parser(
        "render-training",
        help="render a training run epoch by epoch from a log file and a .nir file",
    )
    training.add_argument("log", help="training log (JSON, see neurovisnn.modules.train.log)")
    training.add_argument("network", help=".nir file of the network, for the diagram")
    training.add_argument("-o", "--output", default="out/training")
    training.add_argument("--population", help="population of the log to show (if it has several)")
    training.add_argument(
        "--accuracy",
        action="append",
        default=[],
        metavar="NAME",
        help="scalar of the log drawn as a share in [0, 1]; repeat it, the first is emphasised",
    )
    training.add_argument(
        "--mark",
        action="append",
        default=[],
        metavar="LABEL=EPOCH",
        help="vertical line at an epoch, for instance kept=112; can be repeated",
    )
    training.add_argument("--still-at-epoch", type=int, help="default: the last epoch")
    training.add_argument("--frames-per-epoch", type=int, default=3)
    training.add_argument("--title", default="")
    training.add_argument("--footer", default="")
    training.add_argument("--scene", help="scene file (narrative R5) instead of --title")
    training.add_argument("--raw-kinds", action="store_true", help="do not infer E/I from weights")
    training.add_argument("--no-video", action="store_true", help="write the SVG and JSON only")
    training.add_argument("--page", action="store_true", help=_PAGE_HELP)
    training.set_defaults(run=_cmd_render_training)

    sub.add_parser("doctor", help="check the installation").set_defaults(run=_cmd_doctor)
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = _parser().parse_args(argv)
    try:
        return int(args.run(args))
    except (MissingExtra, ModelError, SceneError, NotImplementedError, FileNotFoundError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        if isinstance(exc, MissingExtra) and args.command == "demo":
            print("       or add --no-video to write the SVG and JSON files only", file=sys.stderr)
        return 2
