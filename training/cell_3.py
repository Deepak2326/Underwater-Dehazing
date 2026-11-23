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