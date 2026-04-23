import os
from flask import Flask, render_template, request, redirect, url_for, flash
from werkzeug.utils import secure_filename
import torch
import timm
from PIL import Image
from torchvision import transforms

app = Flask(__name__)
app.secret_key = 'secret'
UPLOAD_FOLDER = 'uploads'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)

CHECKPOINT = 'model.pth'
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

model = timm.create_model('efficientformerv2_s1', pretrained=False, num_classes=2)
ckpt  = torch.load(CHECKPOINT, map_location=device ,weights_only=False)
model.load_state_dict(ckpt['model_state_dict'])
model.eval().to(device)
idx_to_class = ckpt.get('idx_to_class', {0:'FAKE', 1:'REAL'})

transform = transforms.Compose([
    transforms.Resize((224,224)),
    transforms.ToTensor(),
    transforms.Normalize([0.485,0.456,0.406],[0.229,0.224,0.225])
])

ALLOWED = {'png','jpg','jpeg','webp','bmp'}

def allowed(filename):
    return '.' in filename and filename.rsplit('.',1)[1].lower() in ALLOWED

@app.route('/', methods=['GET','POST'])
def index():
    if request.method == 'POST':
        f = request.files.get('image')
        if not f or f.filename == '':
            flash('No file selected')
            return redirect(request.url)
        if not allowed(f.filename):
            flash('Only images allowed (png, jpg, jpeg, webp, bmp)')
            return redirect(request.url)
        path = os.path.join(UPLOAD_FOLDER, secure_filename(f.filename))
        f.save(path)
        img    = Image.open(path).convert('RGB')
        tensor = transform(img).unsqueeze(0).to(device)
        with torch.no_grad():
            probs = torch.softmax(model(tensor), dim=1).squeeze()
        fake_i = next((i for i,c in idx_to_class.items() if c.lower() in ('fake','ai')), 0)
        real_i = 1 - fake_i
        ai_prob   = float(probs[fake_i]) * 100
        real_prob = float(probs[real_i]) * 100
        label     = 'AI Generated' if ai_prob > real_prob else 'Real'
        confidence = max(ai_prob, real_prob)
        return render_template('result.html', label=label,
                               ai_prob=round(ai_prob,2),
                               real_prob=round(real_prob,2),
                               confidence=round(confidence,2),
                               filename=f.filename)
    return render_template('index.html')

if __name__ == '__main__':
    app.run(debug=True, port=8000)