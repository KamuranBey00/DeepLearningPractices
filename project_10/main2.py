"""vision encoder

ViT = Vision Transformator

"""

from transformers import VisionEncoderDecoderModel,ViTImageProcessor,AutoTokenizer #model, gorsel processor,tokenizer

from PIL import Image

import requests

import torch

model = VisionEncoderDecoderModel.from_pretrained("nlpconnect/vit-gpt2-image-captioning")

processor = ViTImageProcessor.from_pretrained("nlpconnect/vit-gpt2-image-captioning")

tokenizer = AutoTokenizer.from_pretrained("nlpconnect/vit-gpt2-image-captioning")

img_url = "https://www.atlanticcouncil.org/wp-content/uploads/2024/01/2023-09-29T150358Z_1760665048_RC2DI3AQ3UQ6_RTRMADP_3_UKRAINE-CRISIS-MOSCOW-RALLY-1024x687.jpg"

image = Image.open(requests.get(img_url,stream = True).raw).convert("RGB")

pixel_values = processor(images = image, return_tensors = "pt").pixel_values

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

model.to(device)

pixel_values = pixel_values.to(device)

output_ids = model.generate(pixel_values, max_length = 32 )

caption = tokenizer.decode(output_ids[0],skip_tokens = True)

print(f"ViT-GPT2 aciklamasi : {caption}")



