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