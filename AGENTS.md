# AGENTS.md

## Project Context

This repository is for a basic IoT homework project. The current component being built uses the MacBook Pro camera as the input source, captures streaming video, and performs local computer-side inference with object detection packages such as YOLO.

The target use case is simple visual recognition from the live camera stream, such as detecting human faces or people in the video feed.

The implementation should prioritize low-latency local inference that can run on the user's own MacBook Pro. Use the Apple Silicon M-series acceleration path, such as PyTorch MPS, when it is practical and keeps the project simple.

## Development Requirements

- Keep the code highly modular.
- Avoid duplicated implementations of the same logic.
- Prefer small, focused modules with clear responsibilities, such as camera capture, model loading, inference, result formatting, and display/output.
- Keep implementations concise and easy to follow.
- Focus on mainstream, expected use cases for the homework project.
- Do not add defensive handling for extreme or unlikely edge cases.
- Do not manually check and raise custom errors for cases where the program would fail naturally anyway.
- Avoid overengineering, broad abstraction layers, or complex fallback paths unless they are directly needed for the basic IoT workflow.
- Keep the camera-to-inference loop lightweight enough for interactive local use.
- Prefer lightweight detection tooling such as YOLO for the basic visual recognition workflow.

## Expected Coding Style

- Use clear function and module names that describe their role in the camera-to-inference pipeline.
- Reuse shared helpers instead of copying logic across files.
- Keep dependencies practical for local development on a MacBook Pro.
- Prefer readable, direct code over clever or heavily generalized code.

## Environment

- Use the `isem558` conda environment for analysis, debugging, smoke tests, and local runs.
- Keep package choices compatible with local MacBook Pro development.
- Prefer PyTorch with MPS support when running on Apple Silicon.
- Use lightweight YOLO tooling, such as the `ultralytics` package, for object detection unless the project requirements change.
