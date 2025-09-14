################ All this code is required only because pytorch library
# maked functional_tensor module private (_functional_tensor)
import sys
import types
from torchvision.transforms._functional_tensor import rgb_to_grayscale

# Create a module for `torchvision.transforms.functional_tensor`
functional_tensor = types.ModuleType("torchvision.transforms.functional_tensor")
functional_tensor.rgb_to_grayscale = rgb_to_grayscale

# Add this module to sys.modules so other imports can access it
sys.modules["torchvision.transforms.functional_tensor"] = functional_tensor
###############


import gfpgan

def enhance_img(img, bbox=None):
    img = img.copy()

    model = gfpgan.GFPGANer(model_path="models/GFPGANv1.4.pth",
                    upscale=1,
                    device="cpu")
    
    if bbox is not None:
        x1, y1, x2, y2 = bbox.astype(int).clip(min=0).tolist()
        face_crop = img[y1:y2, x1:x2, :]
        _, _, enhanced_face = model.enhance(face_crop)
        img[y1:y2, x1:x2, :] = enhanced_face
    else:
        _, _, img = model.enhance(img)
    return img

if __name__ == '__main__':
    import cv2
    import sys

    if len(sys.argv) != 3:
        print("Command format:")
        print("python image_enhancer.py input.jpg output.jpg")
        exit()

    img = cv2.imread(sys.argv[1])
    img = enhance_img(img)
    print(f"Result has saved to {sys.argv[2]}")
    cv2.imwrite(sys.argv[2], img)