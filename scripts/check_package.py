from __future__ import annotations

import json
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
EXAMPLE = ROOT / "examples" / "minimax_h3_multikeyframe_api.json"


def require(condition: bool, message: str) -> None:
    if not condition:
        raise SystemExit(message)


def main() -> None:
    required = [
        ROOT / "__init__.py",
        ROOT / "nodes.py",
        ROOT / "README.md",
        ROOT / "pyproject.toml",
        EXAMPLE,
    ]
    for path in required:
        require(path.is_file(), f"missing package file: {path}")

    workflow = json.loads(EXAMPLE.read_text(encoding="utf-8"))
    guides = [
        (node_id, node)
        for node_id, node in workflow.items()
        if node.get("class_type") == "MiniMaxH3AddImageGuideBackport"
    ]
    require(len(guides) == 4, "example must contain four keyframe guide nodes")
    require(
        [node["inputs"]["frame_idx"] for _, node in guides] == [72, 120, 168, 216],
        "example guide frame indices are incorrect",
    )
    require(
        workflow["105:16"]["inputs"]["conditioning"] == ["203", 0],
        "BasicGuider must consume the final guide",
    )
    require(
        workflow["105:14"]["inputs"]["latent_image"] == ["105:104", 1],
        "sampler must consume the original H3 latent",
    )
    require(
        workflow["204"]["class_type"] == "Video Slice"
        and workflow["204"]["inputs"]["duration"] == 10,
        "example must trim the generated video to 10 seconds",
    )
    print("package check passed")


if __name__ == "__main__":
    main()

