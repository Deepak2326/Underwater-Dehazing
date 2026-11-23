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