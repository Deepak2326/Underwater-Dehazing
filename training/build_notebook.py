"""Build the revised Colab notebook from separately reviewable cells."""
import json
from pathlib import Path

cells = []
def cell(source):
    cells.append(dict(cell_type='code', execution_count=None, metadata={}, outputs=[],
                      source=source.strip().splitlines(keepends=True)))

cell('''
# AquaClear v2: independent, reproducible experiment. Original model is preserved.
import os, json, hashlib, shutil, time
from pathlib import Path
import numpy as np
import tensorflow as tf
import matplotlib.pyplot as plt
from PIL import Image, ImageOps
from tensorflow import keras
from tensorflow.keras import layers
from sklearn.model_selection import train_test_split
from google.colab import drive
drive.mount('/content/drive')
keras.utils.set_random_seed(42)
RAW = Path('/content/drive/MyDrive/UIEB/raw')
REF = Path('/content/drive/MyDrive/UIEB/reference')
RUN = Path('/content/drive/MyDrive/UIEB/aquaclear_v2')
RUN.mkdir(parents=True, exist_ok=True)
SIZE, BATCH = 256, 8
print('TensorFlow:', tf.__version__, 'GPU:', tf.config.list_physical_devices('GPU'))
if not tf.config.list_physical_devices('GPU'):
    raise RuntimeError('Select Runtime > Change runtime type > T4 GPU before training.')
''')

cell('''
# Audit filename pairing, decode integrity, dimensions and duplicate input images.
def index_images(folder):
    result = {}
    for p in sorted(folder.iterdir()):
        if p.suffix.lower() in {'.jpg', '.jpeg', '.png'}:
            if p.stem in result:
                raise ValueError(f'Duplicate stem: {p.stem} in {folder}')
            result[p.stem] = p
    return result
raw, ref = index_images(RAW), index_images(REF)
names = sorted(raw.keys() & ref.keys())
print('Matched:', len(names), 'Unmatched raw:', len(raw.keys()-ref.keys()),
      'Unmatched reference:', len(ref.keys()-raw.keys()))
assert len(names) >= 100, 'Too few matched pairs. Check dataset paths.'
seen, unique = set(), []
local_raw, local_ref = Path('/content/uieb_v2/raw'), Path('/content/uieb_v2/reference')
local_raw.mkdir(parents=True, exist_ok=True)
local_ref.mkdir(parents=True, exist_ok=True)
for name in names:
    with Image.open(raw[name]) as a, Image.open(ref[name]) as b:
        a.load(); b.load()
        assert a.size == b.size, f'Misaligned dimensions: {name}'
        digest = hashlib.sha256(a.convert('RGB').tobytes()).hexdigest()
    if digest in seen:
        continue
    seen.add(digest); unique.append(name)
    shutil.copy2(raw[name], local_raw / raw[name].name)
    shutil.copy2(ref[name], local_ref / ref[name].name)
# Preserve the OLD validation split: the deployed model never trained on these names.
# Reserve half for validation and half for an untouched final comparison.
old_train, old_holdout = train_test_split(names, test_size=0.1, random_state=42)
val_names, test_names = train_test_split(old_holdout, test_size=0.5, random_state=43)
valid = set(unique)
splits = {k: [n for n in ns if n in valid] for k, ns in
          [('train', old_train), ('validation', val_names), ('test', test_names)]}
assert all(splits.values())
(RUN / 'splits.json').write_text(json.dumps(splits, indent=2))
print({k: len(v) for k,v in splits.items()})
def read_rgb(path):
    x = tf.io.decode_image(tf.io.read_file(path), channels=3, expand_animations=False)
    x.set_shape([None,None,3])
    return tf.image.convert_image_dtype(x, tf.float32)
def load_pair(a,b):
    a,b = read_rgb(a), read_rgb(b)
    # Identical resize and RGB/[0,1] preprocessing for both images.
    return (tf.image.resize(a,[SIZE,SIZE],antialias=True),
            tf.image.resize(b,[SIZE,SIZE],antialias=True))
def augment(a,b):
    pair = tf.concat([a,b],axis=-1)
    pair = tf.image.random_flip_left_right(pair)
    pair = tf.image.random_flip_up_down(pair)
    pair = tf.image.rot90(pair,tf.random.uniform([],0,4,dtype=tf.int32))
    return pair[...,:3],pair[...,3:]
def dataset(ns, training=False):
    ds = tf.data.Dataset.from_tensor_slices((
        [str(local_raw/raw[n].name) for n in ns],
        [str(local_ref/ref[n].name) for n in ns]))
    ds = ds.map(load_pair,num_parallel_calls=tf.data.AUTOTUNE)
    if training:
        ds = ds.shuffle(128,seed=42).map(augment,num_parallel_calls=tf.data.AUTOTUNE)
    return ds.batch(BATCH).prefetch(2)
train_ds = dataset(splits['train'],True)
val_ds = dataset(splits['validation'])
test_ds = dataset(splits['test'])
# Visually inspect these raw/reference pairs before interpreting any training result.
a,b = next(iter(val_ds))
fig,axes = plt.subplots(3,2,figsize=(8,10))
for i in range(3):
    axes[i,0].imshow(a[i]); axes[i,1].imshow(b[i])
    axes[i,0].set_title('Hazy input'); axes[i,1].set_title('Paired reference')
    for ax in axes[i]: ax.axis('off')
plt.tight_layout(); plt.show()
''')

cell('''
# Residual U-Net: skip connections preserve detail. Zero residual starts at identity.
# Standard Keras layers only; exported inference model needs no custom objects.
def block(x,n):
    x=layers.Conv2D(n,3,padding='same',activation='relu')(x)
    return layers.Conv2D(n,3,padding='same',activation='relu')(x)
inp=keras.Input((None,None,3),name='rgb_0_to_1')
s1=block(inp,24); s2=block(layers.AveragePooling2D(2)(s1),48)
x=block(layers.AveragePooling2D(2)(s2),96)
x=layers.UpSampling2D(interpolation='bilinear')(x)
x=block(layers.Concatenate()([x,s2]),48)
x=layers.UpSampling2D(interpolation='bilinear')(x)
x=block(layers.Concatenate()([x,s1]),24)
delta=layers.Conv2D(3,3,padding='same',kernel_initializer='zeros',
                    bias_initializer='zeros',name='learned_correction')(x)
out=layers.Add(name='input_plus_correction')([inp,delta])
model=keras.Model(inp,out,name='aquaclear_residual_unet')
def restoration_loss(y,p):
    # Do not clip predictions in the loss: out-of-range outputs still need gradients.
    pixel=tf.reduce_mean(tf.sqrt(tf.square(y-p)+1e-6))
    structure=1-tf.reduce_mean(tf.image.ssim(y,p,max_val=1.0))
    edge=tf.reduce_mean(tf.abs(tf.image.sobel_edges(y)-tf.image.sobel_edges(p)))
    color=tf.reduce_mean(tf.abs(tf.reduce_mean(y,[1,2])-tf.reduce_mean(p,[1,2])))
    return pixel+0.2*structure+0.05*edge+0.05*color
def psnr(y,p):
    return tf.image.psnr(y,tf.clip_by_value(p,0.,1.),max_val=1.)
def ssim(y,p):
    return tf.image.ssim(y,tf.clip_by_value(p,0.,1.),max_val=1.)
model.compile(optimizer=keras.optimizers.Adam(2e-4,clipnorm=1.),
              loss=restoration_loss,metrics=[psnr,ssim])
probe=tf.random.uniform([1,128,128,3])
np.testing.assert_allclose(model(probe,training=False).numpy(),probe.numpy(),atol=1e-6)
model.summary()
print('Identity initialization passed. This is a new architecture, not reused old weights.')
''')

cell('''
# Save best weights to Drive after each validation improvement; never overwrite v1.
BEST = str(RUN/'best.weights.h5')
callbacks=[
    keras.callbacks.ModelCheckpoint(BEST,monitor='val_psnr',mode='max',
                                    save_best_only=True,save_weights_only=True),
    keras.callbacks.ReduceLROnPlateau(monitor='val_psnr',mode='max',factor=0.5,
                                    patience=5,min_lr=1e-6,verbose=1),
    keras.callbacks.EarlyStopping(monitor='val_psnr',mode='max',patience=14,
                                 restore_best_weights=True,verbose=1),
    keras.callbacks.CSVLogger(str(RUN/'training.csv')),
    keras.callbacks.TerminateOnNaN()]
history=model.fit(train_ds,validation_data=val_ds,epochs=80,callbacks=callbacks)
model.load_weights(BEST)
print('Restored best validation PSNR checkpoint.')
''')

cell('''
# Evaluate once after model selection; never use the test split for tuning.
old_path=Path('/content/drive/MyDrive/underwater_dehazing.keras')
old_model=keras.models.load_model(old_path,compile=False) if old_path.exists() else None
def scores(y,p):
    p=tf.clip_by_value(p,0.,1.)
    return np.stack([tf.image.psnr(y,p,1.).numpy(),tf.image.ssim(y,p,1.).numpy()],1)
results={'input':[],'v2':[]}
if old_model is not None: results['v1']=[]
for a,b in test_ds:
    results['input'].append(scores(b,a))
    results['v2'].append(scores(b,model(a,training=False)))
    if old_model is not None:
        p=old_model(tf.image.resize(a,[128,128]),training=False)
        p=tf.image.resize(p,[SIZE,SIZE])
        results['v1'].append(scores(b,p))
results={k:np.concatenate(v) for k,v in results.items()}
summary={k:{'PSNR_dB':float(v[:,0].mean()),'SSIM':float(v[:,1].mean())}
         for k,v in results.items()}
summary['fraction_improved_over_input_psnr']=float(
    np.mean(results['v2'][:,0]>results['input'][:,0]))
(RUN/'evaluation.json').write_text(json.dumps(summary,indent=2))
print(json.dumps(summary,indent=2))
print('Test set is small; inspect individual failures and your own photographs too.')
a,b=next(iter(test_ds)); p=tf.clip_by_value(model(a,training=False),0.,1.)
fig,axes=plt.subplots(4,3,figsize=(12,14))
for i in range(4):
    for ax,im,title in zip(axes[i],[a[i],p[i],b[i]],['Hazy','V2 prediction','Reference']):
        ax.imshow(im); ax.set_title(title); ax.axis('off')
plt.tight_layout(); plt.savefig(RUN/'test_comparison.png',dpi=150); plt.show()
# Also display the worst held-out cases; do not select only attractive examples.
worst=np.argsort(results['v2'][:,0]-results['input'][:,0])[:4]
print('Worst PSNR change cases:',[splits['test'][int(i)] for i in worst])
''')

cell('''
# Export an uncompiled candidate, then verify fresh loading without custom objects.
candidate=keras.Model(model.inputs,model.outputs,name='aquaclear_v2_inference')
EXPORT=RUN/'underwater_dehazing_v2.keras'
candidate.save(EXPORT)
reloaded=keras.models.load_model(EXPORT,compile=False)
probe=next(iter(val_ds))[0][:1]
np.testing.assert_allclose(candidate(probe,training=False).numpy(),
                           reloaded(probe,training=False).numpy(),atol=1e-6)
metadata={'input':'RGB float32 [0,1]','recommended_size':[256,256],
          'spatial_dimensions':'multiples of 4','output':'clip to [0,1] before uint8',
          'evaluation':summary,'original_model_preserved':str(old_path)}
(RUN/'inference_metadata.json').write_text(json.dumps(metadata,indent=2))
print('Saved candidate:',EXPORT)
print('Before deployment: review evaluation.json and test_comparison.png.')
print('The current Streamlit app resizes to 128; change to 256 when adopting v2.')
''')

cell('''
# Optional: run this cell to test your own hazy photographs after training.
from google.colab import files
import io
uploaded=files.upload()
for name,data in uploaded.items():
    image=ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    x=np.asarray(image.resize((SIZE,SIZE),Image.Resampling.BILINEAR),dtype=np.float32)/255.
    prediction=np.clip(reloaded(x[None],training=False).numpy()[0],0.,1.)
    enhanced=Image.fromarray(np.uint8(np.rint(prediction*255))).resize(image.size,Image.Resampling.LANCZOS)
    fig,ax=plt.subplots(1,2,figsize=(12,6))
    ax[0].imshow(image); ax[0].set_title('Original hazy image')
    ax[1].imshow(enhanced); ax[1].set_title('V2 candidate (inspect for artifacts)')
    for a in ax:a.axis('off')
    plt.show()
    target=RUN/(Path(name).stem+'_enhanced.png'); enhanced.save(target)
    print('Saved:',target)
''')

if __name__ == '__main__':
    root=Path(__file__).parent
    nb=dict(nbformat=4,nbformat_minor=5,cells=cells,metadata={
        'colab':{'name':'UIEB_improved.ipynb'},'accelerator':'GPU',
        'kernelspec':{'name':'python3','display_name':'Python 3'}})
    (root/'UIEB_improved.ipynb').write_text(json.dumps(nb,indent=2))
    for i,c in enumerate(cells):
        source=''.join(c['source'])
        compile(source,f'cell_{i}','exec')
        (root/f'cell_{i}.py').write_text(source)
    print('Built and syntax-checked',len(cells),'cells')
