"""problem tanimi :resim -> aciklama 
BLIP  Model (Bootstrapping language image Pretraining): otomatik altyazi üretme

hugging face

-multi model

-caption uretme

input = resim -> output -> text

mimari : gorsel encode Vision transformer
  
dil decode transformer tabanli dil modeli

cross attention : gorsel ve metin arasinda bilgi alisverisi saglar

 


"""

from transformers import BlipProcessor,BlipForConditionalGeneration
from PIL import Image
import requests
import torch

processor = BlipProcessor.from_pretrained("Salesforce/blip-image-captioning-base")#gorseli modeleuygun girdi tensorune ceviriri
model = BlipForConditionalGeneration.from_pretrained("Salesforce/blip-image-captioning-base")#gorselden metin uretebilen captioning sürümü


img_url = "https://images.unsplash.com/photo-1525610553991-2bede1a236e2?fm=jpg&q=60&w=3000&ixlib=rb-4.1.0&ixid=M3wxMjA3fDB8MHxzZWFyY2h8Mnx8Y2FmZSUyMHBlb3BsZXxlbnwwfHwwfHx8MA%3D%3D"
image = Image.open(requests.get(img_url,stream=True).raw).convert("RGB")

inputs = processor(image, return_tensors="pt") # gorseli normalize et ve pytorch tensorune cevir

with torch.no_grad():#yalnızca inference için training yapılmaz
    output = model.generate(**inputs)#blip gorselden cikti uretme

caption = processor.decode(output[0],skip_special_tokens = True)

print(f"Uretilen metin :{caption}")














