from pathlib import Path
import math
import imageio.v2 as imageio
import numpy as np

def record_final(device, render_frame, image, output, duration, fps):
    output = Path(output)
    frame_count = math.ceil(duration * fps)

    output.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio.get_writer(
        str(output), fps=fps, codec='libx264',
        pixelformat='yuv420p', macro_block_size=1)

    with writer:
        for frame in range(frame_count):
            t = frame / fps
            command_encoder = device.create_command_encoder()
            render_frame(command_encoder, t)

            submission = device.submit_command_buffer(command_encoder.finish())
            device.wait_for_submit(submission)

            rgba = image.to_numpy()
            rgb = rgba[:, :, :3]
            rgb = np.clip(rgb, 0.0, 1.0)
            # sRGB conversion
            rgb = np.where(
                rgb <= 0.0031308,
                12.92 * rgb,
                1.055 * np.power(rgb, 1.0 / 2.4) - 0.055
            )
            rgb = np.ascontiguousarray(
                (rgb * 255.0 + 0.5).astype(np.uint8))
            writer.append_data(rgb)

    print(f'Saved {output}')
