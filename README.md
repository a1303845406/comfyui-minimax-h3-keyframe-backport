# MiniMax H3 Keyframe Backport for ComfyUI 0.33.1

这是一个无额外依赖的 ComfyUI 自定义节点包，为 `v0.33.1` 补充 MiniMax H3 单张图片中间关键帧能力，不修改 ComfyUI 核心文件。

## 为什么需要它

ComfyUI `v0.33.1` 的 `MiniMaxH3ImageToVideo` 能生成首帧/末帧条件，但底层 `PackedLayout` 会拒绝任何中间关键帧。本包只在检测到该旧接口时安装最小布局兼容层，并注册一个不会与官方节点重名的节点：

```text
MiniMax H3 中间关键帧（0.33.1兼容）
class_type: MiniMaxH3AddImageGuideBackport
```

## 安装

1. 关闭 ComfyUI。
2. 解压后把整个目录复制到：

   ```text
   ComfyUI/custom_nodes/comfyui-minimax-h3-keyframe-backport
   ```

3. 确认目录层级如下，不要多套一层：

   ```text
   ComfyUI/custom_nodes/comfyui-minimax-h3-keyframe-backport/__init__.py
   ComfyUI/custom_nodes/comfyui-minimax-h3-keyframe-backport/nodes.py
   ```

4. 启动 ComfyUI，在节点搜索中输入“MiniMax H3 中间关键帧”。
5. 控制台应出现：

   ```text
   Installed MiniMax H3 middle-keyframe layout backport for ComfyUI 0.33.1
   ```

不需要安装 Python 依赖，不需要替换模型文件。

## 连接方式

```text
MiniMaxH3ImageToVideo.positive
  → 关键帧@72.positive
  → 关键帧@120.positive
  → 关键帧@168.positive
  → 关键帧@216.positive
  → BasicGuider.conditioning

MiniMaxH3ImageToVideo.latent
  ├→ 每个关键帧节点的 latent
  └→ SamplerCustomAdvanced.latent_image

视频 VAELoader.VAE
  ├→ MiniMaxH3ImageToVideo.vae
  └→ 每个关键帧节点的 vae
```

24 FPS 时间换算：

| 时间 | `frame_idx` | 图片角色 |
|---:|---:|---|
| 3 秒 | 72 | 正脸，锁住前三秒 |
| 5 秒 | 120 | 人物自身左侧脸 |
| 7 秒 | 168 | 正脸 |
| 9 秒 | 216 | 人物自身右侧脸 |

起始正脸仍连接 `MiniMaxH3ImageToVideo.first_frame`，无需再在第 0 帧重复添加。

## 示例 API 工作流

`examples/minimax_h3_multikeyframe_api.json` 基于标准 H3 I2V 工作流，使用以下占位文件：

```text
front.png
subject_left.png
subject_right.png
```

先把三张图片上传到 ComfyUI `input` 目录，或在界面中重新选择图片。API 示例最终用 `Video Slice` 把 H3 的 243 帧输出裁成严格 10 秒。

## 限制

- 目标版本：ComfyUI `v0.33.1`。
- 只支持单张图片引导，不支持音频或短视频引导。
- 只支持 `MiniMaxH3ImageToVideo`/FL2VA，不支持和 `MiniMaxH3ReferenceToVideo` 混用。
- 不要连接 `LTXVAddGuide`；LTX-Video 与 MiniMax H3 的 latent 布局不同。
- 最多 16 个关键帧；重复帧号会直接报错。
- 后续 ComfyUI 正式版包含原生 `MiniMaxH3AddGuide` 后，建议改用官方节点并移除本兼容包。

## 验证

在本目录运行：

```powershell
python -m unittest discover -s tests -v
python scripts/check_package.py
```

测试覆盖：0.33.1 布局补丁、中间帧坐标、负帧号、重复/越界帧、Ref2VA 冲突和示例 API 连线。

## 兼容性与维护状态

本项目是面向 ComfyUI `v0.33.1` 的兼容层，不代表 MiniMax 或 ComfyUI 官方项目。上游提供等价原生节点后，本项目将只维护安全问题和严重缺陷。

## 参与贡献

提交问题或代码前请阅读 [CONTRIBUTING.md](CONTRIBUTING.md)。安全漏洞请按 [SECURITY.md](SECURITY.md) 私下报告，不要公开披露。

## 开源许可

本项目使用 [MIT License](LICENSE)。
