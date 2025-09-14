# Simple image face swap: PyQt + Insightface + GFPGANv1.4.pth
Tested on python 3.12.3
### Functionality:
- Select target image
- Select target face from list
- Select source face image
- Swap target face with source
- Enhance swap results
- Save results

### Before
<img src="preview/before.png" width=40% height=40%>  

### After
<img src="preview/after.png" width=40% height=40%>

### Installation:
1. Install packages  
`pip install -r requirements-torch.txt`  
`pip install -r requirements.txt`  
2. Download models  
Place GFPGANv1.4.pth and inswapper_128.onnx inside models folder  
  
### Usage
    python gui.py

### Troubleshoot
- If you see "GLIBCXX_3.4.32' not found":  
`conda install -c conda-forge libstdcxx-ng`