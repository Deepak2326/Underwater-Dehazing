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