"""Gradio GUI for video anonymization with blur options and face whitelist."""

from pathlib import Path
import tempfile
import gradio as gr

from src.anonymization.video_pipeline import process_video

DEFAULT_WEIGHTS = "runs/detect/runs/detect/baseline_yolo11s_1280-2/weights/best.pt"


def run_anonymization(
    video_path: str,
    method: str,
    whitelist_img: str | None,
    conf: float,
    imgsz: int,
) -> tuple[str | None, str | None, str | None, str]:
    """Run the video pipeline from the Gradio UI."""
    if not video_path:
        return None, None, None, "Por favor, sube un vídeo primero."

    out_path = str(Path(tempfile.gettempdir()) / f"anon_{Path(video_path).stem}.mp4")
    debug_path = str(Path(tempfile.gettempdir()) / f"debug_{Path(video_path).stem}.mp4")
    stats = process_video(
        weights=DEFAULT_WEIGHTS,
        input_video=video_path,
        output_video=out_path,
        method=method,
        conf=conf,
        imgsz=int(imgsz),
        whitelist_image=whitelist_img,
        debug_output_video=debug_path,
    )
    return out_path, debug_path, out_path, stats


with gr.Blocks(title="Dashcam & Urban Anonymization") as demo:
    gr.Markdown("# Dashcam & Urban Anonymization (UPNA 2026/27)")
    gr.Markdown(
        "Sube un vídeo, elige el método de anonimización y, si lo deseas, "
        "sube la foto de una persona para **excluirla** de la censura."
    )

    with gr.Row():
        with gr.Column():
            video_in = gr.Video(label="Vídeo de entrada")
            method_in = gr.Dropdown(
                choices=["gaussian", "oval_blur", "pixelate", "mosaic", "solid"],
                value="oval_blur",
                label="Método de blurreado",
            )
            whitelist_in = gr.Image(
                type="filepath",
                label="Persona a NO censurar (opcional)",
            )
            with gr.Row():
                conf_in = gr.Slider(0.1, 0.9, value=0.25, step=0.05, label="Confianza")
                imgsz_in = gr.Dropdown(choices=[640, 960, 1280], value=1280, label="Resolución (imgsz)")
            run_btn = gr.Button("Anonimizar vídeo", variant="primary")

        with gr.Column():
            video_out = gr.Video(label="Vídeo anonimizado")
            debug_out = gr.Video(label="Vídeo con Bounding Boxes y Confianza")
            file_out = gr.File(label="Descargar vídeo (.mp4)")
            stats_out = gr.Textbox(label="Rendimiento (FPS / latencia)")

    run_btn.click(
        fn=run_anonymization,
        inputs=[video_in, method_in, whitelist_in, conf_in, imgsz_in],
        outputs=[video_out, debug_out, file_out, stats_out],
    )


if __name__ == "__main__":
    demo.launch()

