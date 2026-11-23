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