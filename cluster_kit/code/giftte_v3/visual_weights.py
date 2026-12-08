"""Precompute RegNet cache with explicit official TorchVision weight recipe.

Use same map window (in zoom-16 map pixels) for all candidates. TorchVision's
corresponding weight-specific resize/interpolation/crop/normalization is then
applied. No silent random initialization. No use of TTE labels for selection.

Includes standalone MBTilesRaster helper, reusing centered cropping and
TMS handling from previous version.
"""
from __future__ import annotations
import argparse,hashlib,json,os,time
from pathlib import Path
import numpy as np

CANDIDATES = {
    'regnet_y_32gf': ('IMAGENET1K_V1','IMAGENET1K_V2',
                       'IMAGENET1K_SWAG_LINEAR_V1','IMAGENET1K_SWAG_E2E_V1'),
    'regnet_y_8gf': ('IMAGENET1K_V1','IMAGENET1K_V2'),
    'regnet_y_1_6gf': ('IMAGENET1K_V1','IMAGENET1K_V2'),
}


def _sha256(path):
    digest=hashlib.sha256()
    with open(path,'rb') as handle:
        for chunk in iter(lambda:handle.read(8*1024*1024),b''):
            digest.update(chunk)
    return digest.hexdigest()


def regnet_from_weights(variant,weight_name,weights_file=None):
    import torch
    import torchvision.models as m
    models = {
      'regnet_y_32gf':(m.regnet_y_32gf,m.RegNet_Y_32GF_Weights),
      'regnet_y_8gf':(m.regnet_y_8gf,m.RegNet_Y_8GF_Weights),
      'regnet_y_1_6gf':(m.regnet_y_1_6gf,m.RegNet_Y_1_6GF_Weights),
    }
    if variant not in models or weight_name not in CANDIDATES[variant]:
        raise ValueError(f'Not supported: {variant}/{weight_name}. '
                         f'Available: {CANDIDATES}')
    fn,enum=models[variant]
    weights=enum[weight_name]
    if weights_file is None:
        backbone=fn(weights=weights)
    else:
        # Offline path: construct the exact architecture without triggering a
        # TorchVision download, then load an explicitly supplied state_dict.
        backbone=fn(weights=None)
        try:
            checkpoint=torch.load(weights_file,map_location='cpu',weights_only=True)
        except TypeError:
            checkpoint=torch.load(weights_file,map_location='cpu')
        if isinstance(checkpoint,dict) and 'state_dict' in checkpoint:
            checkpoint=checkpoint['state_dict']
        if not isinstance(checkpoint,dict):
            raise TypeError('--weights-file must contain a RegNet state_dict')
        if checkpoint and all(str(k).startswith('module.') for k in checkpoint):
            checkpoint={str(k)[7:]:v for k,v in checkpoint.items()}
        backbone.load_state_dict(checkpoint,strict=True)
    dim=backbone.fc.in_features
    backbone.fc=torch.nn.Identity()
    return backbone.eval(),weights.transforms(),dim


class RasterPointDataset:
    """Lazily opens one MBTiles connection per DataLoader worker.

    Opening the SQLite connection in ``__getitem__``'s process is important:
    SQLite connections must not be inherited by forked workers or shared by
    spawned workers.  The image transform also happens here, so crop/decode,
    resize and normalization can run in parallel while CUDA processes the
    preceding batches.
    """

    def __init__(self,coords,map_path,zoom,window,transform):
        self.coords=coords
        self.map_path=Path(map_path)
        self.zoom=int(zoom)
        self.window=int(window)
        self.transform=transform
        self._raster=None
        self._pid=None

    def __len__(self):
        return len(self.coords)

    def _get_raster(self):
        pid=os.getpid()
        if self._raster is None or self._pid!=pid:
            if self._raster is not None:
                self._raster.close()
            from .raster import MBTilesRaster
            self._raster=MBTilesRaster(self.map_path,zoom=self.zoom)
            self._pid=pid
        return self._raster

    def __getitem__(self,index):
        lon,lat=self.coords[index]
        crop=self._get_raster().crop(float(lon),float(lat),size=self.window)
        return self.transform(crop)

    def __getstate__(self):
        state=self.__dict__.copy()
        state['_raster']=None
        state['_pid']=None
        return state

    def __del__(self):
        raster=getattr(self,'_raster',None)
        if raster is not None:
            try:
                raster.close()
            except Exception:
                pass


def _worker_init(_worker_id):
    # PIL/torch work is parallelised across processes, not nested thread pools.
    import torch
    torch.set_num_threads(1)


def _write_metadata(path,payload):
    """Atomically publish resumable progress metadata."""
    path=Path(path)
    temporary=path.with_name(path.name+'.tmp')
    temporary.write_text(json.dumps(payload,indent=2),encoding='utf-8')
    temporary.replace(path)


def indexed_cache_paths(embeddings_path):
    """Companion arrays for the lossless indexed visual-cache layout."""
    embeddings_path=Path(embeddings_path)
    prefix=embeddings_path.with_suffix('')
    return (
        prefix.with_name(prefix.name+'_point_ids.npy'),
        prefix.with_name(prefix.name+'_crop_keys.npy'),
        prefix.with_name(prefix.name+'_crop_coords.npy'),
    )


def indexed_cache_index_path(embeddings_path):
    prefix=Path(embeddings_path).with_suffix('')
    return prefix.with_name(prefix.name+'_index.json')


def _atomic_save(path,array):
    path=Path(path)
    temporary=path.with_name(path.name+'.tmp')
    with temporary.open('wb') as handle:
        np.save(handle,array,allow_pickle=False)
    temporary.replace(path)


def _coords_sha256(coords):
    digest=hashlib.sha256()
    digest.update(memoryview(np.ascontiguousarray(coords)).cast('B'))
    return digest.hexdigest()


def _global_pixels(coords,zoom):
    lon=coords[:,0].astype(np.float64,copy=False)
    lat=np.clip(coords[:,1].astype(np.float64,copy=False),-85.05112878,85.05112878)
    world=float((2**int(zoom))*256)
    x=(lon+180.0)/360.0*world
    lat_rad=np.radians(lat)
    y=(1.0-np.arcsinh(np.tan(lat_rad))/np.pi)/2.0*world
    return x,y,world


def _crop_keys(coords,zoom,window):
    """Return exact crop-origin keys used by :meth:`MBTilesRaster.crop`.

    Two coordinates with the same key produce the same raster pixels.  Packing
    the two signed int32 origins into uint64 halves peak memory versus a
    ``(N, 2)`` int64 key matrix on multi-million-trip datasets.
    """
    x,y,_world=_global_pixels(coords,zoom)
    left=np.floor(x-int(window)/2).astype(np.int64)
    top=np.floor(y-int(window)/2).astype(np.int64)
    int32=np.iinfo(np.int32)
    if (left.min(initial=0)<int32.min or left.max(initial=0)>int32.max or
            top.min(initial=0)<int32.min or top.max(initial=0)>int32.max):
        raise ValueError('Raster crop origin does not fit int32')
    return ((left.astype(np.uint64)&np.uint64(0xffffffff))<<np.uint64(32)) | \
           (top.astype(np.uint64)&np.uint64(0xffffffff))


def _tile_keys(coords,zoom):
    x,y,_world=_global_pixels(coords,zoom)
    limit=2**int(zoom)
    tile_x=np.floor(x/256).astype(np.int64)%limit
    tile_y=np.clip(np.floor(y/256).astype(np.int64),0,limit-1)
    return (tile_x.astype(np.uint64)<<np.uint64(32)) | tile_y.astype(np.uint64)


def _tile_centres(unique_keys,zoom):
    tile_x=(unique_keys>>np.uint64(32)).astype(np.float64)
    tile_y=(unique_keys&np.uint64(0xffffffff)).astype(np.float64)
    world=float((2**int(zoom))*256)
    pixel_x=(tile_x+0.5)*256.0
    pixel_y=(tile_y+0.5)*256.0
    lon=pixel_x/world*360.0-180.0
    mercator=np.pi*(1.0-2.0*pixel_y/world)
    lat=np.degrees(np.arctan(np.sinh(mercator)))
    return np.stack([lon,lat],axis=1).astype(np.float32)


def _prepare_indexed_layout(coords,out_path,zoom,window,dedup_unit):
    point_ids_path,crop_keys_path,crop_coords_path=indexed_cache_paths(out_path)
    index_path=indexed_cache_index_path(out_path)
    companions=(point_ids_path,crop_keys_path,crop_coords_path)
    expected_index={
        'cache_layout':'indexed_visual_v1',
        'dedup_unit':str(dedup_unit),
        'zoom':int(zoom),
        'window_pixels':int(window),
        'n_positions':int(len(coords)),
        'coords_sha256':_coords_sha256(coords),
    }
    if all(path.is_file() for path in companions) and index_path.is_file():
        saved_index=json.loads(index_path.read_text(encoding='utf-8'))
        if any(saved_index.get(key)!=value for key,value in expected_index.items()):
            raise ValueError('Cached visual index does not match trips/zoom/window/dedup mode')
        point_ids=np.load(point_ids_path,mmap_mode='r')
        unique_keys=np.load(crop_keys_path,mmap_mode='r')
        unique_coords=np.load(crop_coords_path,mmap_mode='r')
        if len(point_ids)!=len(coords):
            raise ValueError('Indexed visual cache point count does not match trips.npz')
        if len(unique_keys)!=len(unique_coords):
            raise ValueError('Indexed visual cache key/coordinate counts disagree')
        if point_ids.ndim!=1 or unique_keys.ndim!=1 or unique_coords.shape!=(len(unique_keys),2):
            raise ValueError('Malformed indexed visual cache companion arrays')
        if len(point_ids) and int(point_ids.max())>=len(unique_keys):
            raise ValueError('Indexed visual cache contains an out-of-range embedding id')
        return point_ids,unique_keys,unique_coords

    # A previous process may have stopped between atomic companion writes.
    # Recomputing all three is safe while the embedding file does not exist.
    if Path(out_path).exists():
        required=companions+(index_path,)
        missing=[str(path) for path in required if not path.is_file()]
        raise ValueError(f'Indexed embedding cache has missing companions: {missing}')
    if dedup_unit=='crop':
        keys=_crop_keys(coords,zoom,window)
    elif dedup_unit=='tile':
        keys=_tile_keys(coords,zoom)
    else:
        raise ValueError(f'Unknown dedup_unit: {dedup_unit}')
    unique_keys,first,inverse=np.unique(
        keys,return_index=True,return_inverse=True)
    if len(unique_keys)<=np.iinfo(np.int32).max:
        inverse=inverse.astype(np.int32,copy=False)
    unique_coords=(coords[first].astype(np.float32,copy=False) if dedup_unit=='crop'
                   else _tile_centres(unique_keys,zoom))
    _atomic_save(point_ids_path,inverse)
    _atomic_save(crop_keys_path,unique_keys)
    _atomic_save(crop_coords_path,unique_coords)
    _write_metadata(index_path,{**expected_index,'n_unique':int(len(unique_keys))})
    return inverse,unique_keys,unique_coords


def extract(map_path,trips_path,out_path,variant,weight,window,zoom,batch_size,device,
            limit=0,weights_file=None,workers=4,prefetch_factor=2,
            checkpoint_every=100,dedup_unit='crop',index_only=False):
    import torch
    from torch.utils.data import DataLoader
    if batch_size<1:raise ValueError('batch_size must be positive')
    if workers<0:raise ValueError('workers cannot be negative')
    if prefetch_factor<1:raise ValueError('prefetch_factor must be positive')
    if checkpoint_every<1:raise ValueError('checkpoint_every must be positive')
    out_path=Path(out_path);meta=out_path.with_suffix('.json')
    with np.load(trips_path) as d:
        coords=d['coords'].copy()
    n_positions=len(coords) if limit<=0 else min(len(coords),int(limit))
    coords=coords[:n_positions]
    existing=None
    if out_path.exists() and meta.exists():
        existing=json.loads(meta.read_text(encoding='utf-8'))
        if existing.get('cache_layout')!='indexed_visual_v1':
            raise ValueError(
                'Existing cache uses the old dense layout; choose a new --out path')
    point_ids,unique_keys,unique_coords=_prepare_indexed_layout(
        coords,out_path,zoom,window,dedup_unit)
    n=len(unique_coords)
    reduction=(n_positions/max(n,1))
    print(f'[dedup] unit={dedup_unit} positions={n_positions} unique={n} '
          f'reduction={reduction:.2f}x',flush=True)
    if index_only:
        print(f'[dedup] index cached next to {out_path}; RegNet was not loaded',flush=True)
        return
    if existing is not None and bool(existing.get('complete')):
        expected_basic={
            'variant':variant,'weight':weight,'window_pixels':int(window),
            'zoom':int(zoom),'n':int(n),'n_positions':int(n_positions),
            'cache_layout':'indexed_visual_v1','dedup_unit':str(dedup_unit),
            'map':str(Path(map_path).resolve()),'trips':str(Path(trips_path).resolve()),
            'weights_source':('torchvision' if weights_file is None else
                              str(Path(weights_file).resolve())),
        }
        if any(existing.get(key)!=value for key,value in expected_basic.items()):
            raise ValueError('Existing cache has different settings; use a separate --out')
        if weights_file is not None and existing.get('weights_sha256')!=_sha256(weights_file):
            raise ValueError('Existing cache was produced by different RegNet weights')
        completed=np.load(out_path,mmap_mode='r')
        expected_shape=(n,int(existing.get('dim',-1)))
        if completed.shape!=expected_shape or int(existing.get('done',-1))!=n:
            raise ValueError('Completed visual cache shape/progress metadata is inconsistent')
        print(f'Saved {out_path}: {n} x {expected_shape[1]}, float16 '
              f'(already complete; RegNet was not loaded)',flush=True)
        return
    model,transform,dim=regnet_from_weights(variant,weight,weights_file)
    model=model.to(device).eval()
    if str(device).startswith('cuda'):
        torch.set_float32_matmul_precision('high')
        torch.backends.cudnn.benchmark=True
        model=model.to(memory_format=torch.channels_last)
    companion_paths=indexed_cache_paths(out_path)
    signature={'variant':variant,'weight':weight,'window_pixels':int(window),
          'zoom':int(zoom),'n':int(n),'n_positions':int(n_positions),
          'n_unique_crops':int(n),'deduplication_ratio':float(reduction),
          'cache_layout':'indexed_visual_v1','dedup_unit':str(dedup_unit),
          'dim':int(dim),
          'map':str(Path(map_path).resolve()),'trips':str(Path(trips_path).resolve()),
          'point_ids_file':companion_paths[0].name,
          'crop_keys_file':companion_paths[1].name,
          'crop_coords_file':companion_paths[2].name,
          'preprocess':str(transform),
          'weights_source':('torchvision' if weights_file is None else str(Path(weights_file).resolve())),
          'weights_sha256':(None if weights_file is None else _sha256(weights_file))}
    out_path.parent.mkdir(parents=True,exist_ok=True)
    if out_path.exists() and meta.exists():
        old=json.loads(meta.read_text())
        if any(old.get(k)!=v for k,v in signature.items()):
            raise ValueError('Existing cache has different settings; use a separate --out')
        arr=np.load(out_path,mmap_mode='r+')
        if arr.shape!=(n,dim):raise ValueError('Cache shape mismatch')
        start=int(old.get('done',0))
    elif not out_path.exists() and not meta.exists():
        arr=np.lib.format.open_memmap(out_path,mode='w+',dtype=np.float16,shape=(n,dim))
        start=0
        arr.flush()
        _write_metadata(meta,{**signature,'done':0,'complete':n==0})
    else: raise ValueError('Partial cache files; remove or choose another output path')

    if start>=n:
        print(f'Saved {out_path}: {n} x {dim}, float16 (already complete)',flush=True)
        return

    dataset=RasterPointDataset(
        unique_coords[start:n],map_path=map_path,zoom=zoom,window=window,transform=transform)
    loader_args=dict(
        dataset=dataset,batch_size=batch_size,shuffle=False,drop_last=False,
        num_workers=workers,pin_memory=str(device).startswith('cuda'))
    if workers>0:
        loader_args.update(
            prefetch_factor=prefetch_factor,persistent_workers=True,
            worker_init_fn=_worker_init)
    loader=DataLoader(**loader_args)

    processed=start
    last_checkpoint=start
    started=time.monotonic()
    try:
        with torch.inference_mode():
            for batch_index,x in enumerate(loader,1):
                a=processed
                b=min(a+len(x),n)
                x=x.to(device,non_blocking=True,memory_format=torch.channels_last)
                with torch.autocast(device_type='cuda',enabled=str(device).startswith('cuda')):
                    z=model(x)
                # Keep the device-to-host transfer at the cache's native FP16
                # width instead of expanding to FP32 and immediately shrinking
                # it again on the CPU.
                arr[a:b]=z.to(dtype=torch.float16).cpu().numpy()
                processed=b
                checkpoint=(batch_index%checkpoint_every==0 or b==n)
                if checkpoint:
                    arr.flush()
                    _write_metadata(meta,{**signature,'done':b,'complete':b==n})
                    last_checkpoint=b
                if batch_index==1 or checkpoint:
                    elapsed=max(time.monotonic()-started,1e-9)
                    rate=(b-start)/elapsed
                    eta=(n-b)/rate/3600 if rate>0 else float('inf')
                    print(f'[{variant}/{weight}] {b}/{n} '
                          f'({rate:.1f} points/s, ETA {eta:.2f} h)',flush=True)
    finally:
        # A graceful Ctrl+C loses no completed batches.  A hard kill can only
        # require recomputing work since the preceding periodic checkpoint.
        if processed!=last_checkpoint:
            arr.flush()
            _write_metadata(
                meta,{**signature,'done':processed,'complete':processed==n})
    print(f'Saved {out_path}: {n} x {dim}, float16',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--list',action='store_true')
    p.add_argument('--map',type=Path)
    p.add_argument('--trips',type=Path)
    p.add_argument('--out',type=Path)
    p.add_argument('--variant',default='regnet_y_32gf',choices=list(CANDIDATES))
    p.add_argument('--weight',default='IMAGENET1K_V2')
    p.add_argument('--weights-file',type=Path,
                   help='local official RegNet state_dict; prevents any network download')
    p.add_argument('--window-pixels',type=int,default=384)
    p.add_argument('--zoom',type=int,default=16)
    p.add_argument('--batch-size',type=int,default=4)
    p.add_argument('--workers',type=int,default=min(4,os.cpu_count() or 1),
                   help='parallel MBTiles crop/transform worker processes')
    p.add_argument('--prefetch-factor',type=int,default=2,
                   help='prepared batches queued per worker')
    p.add_argument('--checkpoint-every',type=int,default=100,
                   help='flush cache and progress metadata every N batches')
    p.add_argument('--dedup-unit',choices=('crop','tile'),default='crop',
                   help='crop is pixel-exact; tile embeds one centred window per XYZ tile')
    p.add_argument('--index-only',action='store_true',
                   help='build/cache the deduplication index without loading RegNet')
    p.add_argument('--device',default='cuda')
    p.add_argument('--limit-points',type=int,default=0,
                   help='Smoke only: a partial cache cannot be used to train full dataset')
    a=p.parse_args()
    if a.list:
        for k,v in CANDIDATES.items(): print(k,':',', '.join(v))
        return
    if not (a.map and a.trips and a.out):
        p.error('--map --trips --out are required unless --list')
    extract(a.map,a.trips,a.out,a.variant,a.weight,a.window_pixels,a.zoom,
            a.batch_size,a.device,a.limit_points,a.weights_file,a.workers,
            a.prefetch_factor,a.checkpoint_every,a.dedup_unit,a.index_only)
if __name__=='__main__':main()
