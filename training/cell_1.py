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