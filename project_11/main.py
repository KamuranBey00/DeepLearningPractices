"""problem tanimi:still transferi


"""

import torch 
import torch.nn as nn
import torch.optim as optim
from torchvision import models, transforms
from PIL import Image
import matplotlib.pyplot as plt
from tqdm import tqdm
from torchvision.models import VGG19_Weights

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_image(image_path, max_size = 400, shape = None):
    """image_path : dosya yolu
        max_size: gorselin maksimum pikseli,
        shape: Still resmi ile ayni boyuta esitlemek icin (h,w) tuple
        """
    image = Image.open(image_path).convert("RGB")
    if shape is not None:
        size = shape #still ve icerik H x W
    else:
        size = max(image.size)# uzunkenari al
        if size > max_size:
            size = max_size
            
    #donusumler
    in_transform = transforms.Compose([
        transforms.Resize((size,size) if isinstance(size,int)else size),
        transforms.ToTensor(),
        transforms.Normalize(
            mean = [0.485, 0.456, 0.406],#her kanal icin ortalama
            std = [0.229, 0.224, 0.225] # her kanal icin standart sapma
            )
        
    ])    
    
    image = in_transform(image)[:3,:,:].unsqueeze(0) #(3,h,w) -> (1,3,h,w)
    return image.to(device)
        

def im_convert(tensor):
    """
    
    tensoru rekraradan 0-1 araliginda ve (h,w,3 ) formuna getir
    
    """
        
    image = tensor.clone().detach().cpu().squeeze(0)
    #std ile carp ve mean ile topla ters normalizasyon yap 
    image = image * torch.tensor([0.229,0.224,0.225]).view(3,1,1)
    image = image + torch.tensor([0.485, 0.456, 0.406]).view(3,1,1)
    image = image.clamp(0,1) # degerleri 0-1 arasina sikistirma
    return image.permute(1,2,0).numpy() #(3,h,w)

def gram_matrix(tensor):
    """"
        (C,H,W)-> (C,H*W) = A, A x A.T= gram matrix
    """
    _, d ,h ,w = tensor.size()
    tensor = tensor.view(d, h*w)
    return torch.mm(tensor, tensor.t())



class VGGFeatures(nn.Module):
    """
        imagenet  ile pre trained yapilan vgg19 dan hem icerik hem stik bilgisini cekelim 
        

    """
    def __init__(self):
        super(VGGFeatures,self ).__init__()
        
        # sadeceilk 29 katman (conv5_1 dahil ) yeterli 
        self.vgg = models.vgg19(weights=VGG19_Weights.DEFAULT).features[:29].to(device).eval()
        for param in self.vgg.parameters():
            param.requires_grad = False # ağırlıkları sabit tut
            
        #katman isim eslestirmesi
        self.layers= {
            "0":"conv1_1",
            "5":"conv2_1",
            "10":"conv3_1",
            "19":"conv4_1",
            "21":"conv4_2",
            "28":"conv5_1"
        }
        
    def forward(self, x):   
        features = {}
        for name, layer in self.vgg._modules.items():
            x = layer(x)
            if name in self.layers:
                features[self.layers[name]] = x # kaydet
        return features
              
def run_style_transfer(content_img,# cevirmek istedigimiz goruntu yani icerik
                       style_img,#stilini kullanmak istedigimiz goruntu
                       steps = 2000,#iter
                        style_wight = 1e12, # stil kaybi katsayisi
                        content_weight = 1 ):#icerik kaybi katsayisi
    # hedef tensoru icerik gorselinden kopyala ve optimize edilecek degisken yapalim
    target = content_img.clone().requires_grad_(True).to(device)
    optimizer = optim.Adam([target], lr = 0.003)
    model = VGGFeatures() #  sabit feature cikarici
    
    for step in tqdm(range(steps)):
        target_features = model(target) # guncel hedef
        content_features = model(content_img) #icerik referansı
        style_features = model(style_img) # sabit stil referansı
        
        #icerik kaybi yalnizca conv4_2 activasyonlar
        content_loss = torch.mean((target_features["conv4_2"] - content_features["conv4_2"])**2)
        
        # still kaybi :secili her katman icin gram matrisi uzakligi bulalim
        
        style_loss = 0
        for layer in ["conv1_1", "conv2_1","conv3_1","conv4_1","conv5_1"]:
            target_feature = target_features[layer]
            style_feature = style_features[layer]
            target_gram = gram_matrix(target_feature)
            style_gram = gram_matrix(style_feature)
            layer_loss = torch.mean((target_gram - style_gram)**2)
            style_loss += layer_loss
            
        total_loss = content_weight * content_loss + style_wight * style_loss
        
        optimizer.zero_grad()
        total_loss.backward() # geri yayilimtarget tensoru (parametreleri) guncelle
        optimizer.step()
        
        if step % 500 == 0:
            print(f"Step : {step}, Total Loss: {total_loss.item():.2f}")
    return target

content = load_image("content.png")
style = load_image("style.png", shape = tuple(content.shape[-2:]))# still gorseli (ayni HxW)

output = run_style_transfer(content,style)

plt.figure(figsize=(10,5))
plt.imshow(im_convert(output))
plt.title("Still transfer sonucu")
plt.axis("off")
plt.show()


