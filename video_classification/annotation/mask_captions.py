"""Blur burned-in caption overlays in annotator clips, keep scene text visible.

Per clip: sample frames at 2 fps -> Vision OCR (accurate) -> classify overlay
boxes (position-stable across samples, @handles, or large near-centered text)
-> cluster into padded rects with time windows -> ffmpeg region blur -> verify
by re-OCR of the masked output.
"""
import json, os, subprocess, sys, tempfile
import Quartz, Vision

HERE = os.path.dirname(os.path.abspath(__file__))
VIDS = os.path.join(HERE, 'human_set_200_videos')
OUT_DIR = os.path.join(HERE, 'human_set_200_videos_masked')
FFMPEG = 'ffmpeg'
FFPROBE = 'ffprobe'
FPS = 2.0
MAX_CLUSTERS = 12
PAD = 0.018

def probe(path):
    out = subprocess.run([FFPROBE,'-v','error','-select_streams','v:0',
                          '-show_entries','stream=width,height:format=duration',
                          '-of','json',path], capture_output=True, text=True)
    j = json.loads(out.stdout)
    st = j['streams'][0]
    return st['width'], st['height'], float(j['format']['duration'])

def ocr(png_path, fast=False):
    url = Quartz.CFURLCreateWithFileSystemPath(None, png_path, Quartz.kCFURLPOSIXPathStyle, False)
    src = Quartz.CGImageSourceCreateWithURL(url, None)
    if src is None: return []
    img = Quartz.CGImageSourceCreateImageAtIndex(src, 0, None)
    if img is None: return []
    handler = Vision.VNImageRequestHandler.alloc().initWithCGImage_options_(img, None)
    req = Vision.VNRecognizeTextRequest.alloc().init()
    req.setRecognitionLevel_(Vision.VNRequestTextRecognitionLevelFast if fast
                             else Vision.VNRequestTextRecognitionLevelAccurate)
    ok, _ = handler.performRequests_error_([req], None)
    if not ok or req.results() is None: return []
    out = []
    for r in req.results():
        cand = r.topCandidates_(1)
        if cand and len(cand):
            bb = r.boundingBox()
            out.append({'text': str(cand[0].string()), 'conf': float(cand[0].confidence()),
                        'x': bb.origin.x, 'y': bb.origin.y, 'w': bb.size.width, 'h': bb.size.height})
    return out

def sample_ocr(path, fast=False):
    """Extract frames at FPS in one pass, OCR each. Returns [(t, boxes)]."""
    frames = []
    with tempfile.TemporaryDirectory() as td:
        subprocess.run([FFMPEG,'-v','error','-i',path,'-vf',f'fps={FPS},scale=720:-2',
                        '-y',os.path.join(td,'f_%04d.png')], capture_output=True)
        for name in sorted(os.listdir(td)):
            k = int(name[2:6])
            t = (k-1)/FPS
            frames.append((t, ocr(os.path.join(td,name), fast=fast)))
    return frames

def center(b): return (b['x']+b['w']/2, b['y']+b['h']/2)

def classify_overlays(frames):
    all_boxes = [(t,b) for t,boxes in frames for b in boxes
                 if b['conf']>0.3 and len(b['text'].strip())>=2]
    overlays = []
    for t,b in all_boxes:
        cx,cy = center(b)
        stable = len({round(t2,1) for t2,b2 in all_boxes if t2!=t
                      and abs(center(b2)[0]-cx)<0.04 and abs(center(b2)[1]-cy)<0.04})
        big = b['h']>0.03 or b['w']>0.45
        handle = b['text'].strip().startswith('@') or 'tiktok' in b['text'].lower()
        if handle or stable>=2 or (stable>=1 and big):
            overlays.append((t,b))
    return overlays

def cluster(overlays):
    """Group overlay boxes by position; return padded rects + time windows."""
    clusters = []
    for t,b in overlays:
        cx,cy = center(b)
        for c in clusters:
            if abs(c['cx']-cx)<0.07 and abs(c['cy']-cy)<0.07:
                c['x0']=min(c['x0'],b['x']); c['y0']=min(c['y0'],b['y'])
                c['x1']=max(c['x1'],b['x']+b['w']); c['y1']=max(c['y1'],b['y']+b['h'])
                c['t0']=min(c['t0'],t); c['t1']=max(c['t1'],t)
                n=c['n']; c['cx']=(c['cx']*n+cx)/(n+1); c['cy']=(c['cy']*n+cy)/(n+1); c['n']=n+1
                break
        else:
            clusters.append({'x0':b['x'],'y0':b['y'],'x1':b['x']+b['w'],'y1':b['y']+b['h'],
                             't0':t,'t1':t,'cx':cx,'cy':cy,'n':1})
    # merge closest until under cap
    while len(clusters) > MAX_CLUSTERS:
        best=None
        for i in range(len(clusters)):
            for j in range(i+1,len(clusters)):
                d=abs(clusters[i]['cx']-clusters[j]['cx'])+abs(clusters[i]['cy']-clusters[j]['cy'])
                if best is None or d<best[0]: best=(d,i,j)
        _,i,j=best; a,b2=clusters[i],clusters[j]
        a['x0']=min(a['x0'],b2['x0']); a['y0']=min(a['y0'],b2['y0'])
        a['x1']=max(a['x1'],b2['x1']); a['y1']=max(a['y1'],b2['y1'])
        a['t0']=min(a['t0'],b2['t0']); a['t1']=max(a['t1'],b2['t1']); a['n']+=b2['n']
        del clusters[j]
    return clusters

def mask(path, out_path):
    W,H,dur = probe(path)
    frames = sample_ocr(path)
    overlays = classify_overlays(frames)
    if not overlays:
        subprocess.run(['cp', path, out_path], check=True)
        return {'clusters': 0, 'boxes': 0}
    clusters = cluster(overlays)
    parts=[]; last='0:v'; k=0
    for c in clusters:
        x0=max(0.0,c['x0']-PAD); y0=max(0.0,c['y0']-PAD)
        x1=min(1.0,c['x1']+PAD); y1=min(1.0,c['y1']+PAD)
        # Vision origin bottom-left -> video top-left
        px=int(x0*W); py=int((1-y1)*H)
        pw=int((x1-x0)*W); ph=int((y1-y0)*H)
        pw -= pw%2; ph -= ph%2; px -= px%2; py -= py%2
        if pw<12 or ph<12: continue
        r = max(2, min(20, pw//6, ph//6))
        cr = max(1, min(r//2, pw//10, ph//10))
        t0=max(0.0,c['t0']-0.75); t1=min(dur,c['t1']+0.75)
        # each intermediate pad may be consumed once -> split before crop+overlay
        parts.append(
            f"[{last}]split[base{k}][tocrop{k}];"
            f"[tocrop{k}]crop={pw}:{ph}:{px}:{py},"
            f"boxblur=luma_radius={r}:luma_power=3:chroma_radius={cr}:chroma_power=3[b{k}];"
            f"[base{k}][b{k}]overlay={px}:{py}:enable='between(t,{t0:.2f},{t1:.2f})'[v{k}]")
        last=f'v{k}'; k+=1
    if not parts:
        subprocess.run(['cp', path, out_path], check=True)
        return {'clusters': 0, 'boxes': len(overlays)}
    fc=';'.join(parts)
    r = subprocess.run([FFMPEG,'-v','error','-i',path,'-filter_complex',fc,
                        '-map',f'[{last}]','-map','0:a?','-c:v','libx264','-crf','20',
                        '-preset','veryfast','-c:a','copy','-y',out_path],
                       capture_output=True, text=True)
    if r.returncode!=0:
        raise RuntimeError(f'ffmpeg failed for {os.path.basename(path)}: {r.stderr[:300]}')
    return {'clusters': len(parts), 'boxes': len(overlays)}

def verify(out_path):
    frames = sample_ocr(out_path, fast=True)
    residual = classify_overlays(frames)
    return len(residual)

if __name__ == '__main__':
    os.makedirs(OUT_DIR, exist_ok=True)
    names = sys.argv[1:]
    if names == ['--all']:
        names = sorted(f for f in os.listdir(VIDS) if f.endswith('.mp4'))
    stats = {}
    for f in names:
        out_path = os.path.join(OUT_DIR, f)
        try:
            s = mask(os.path.join(VIDS,f), out_path)
            s['residual'] = verify(out_path) if s['clusters'] else 0
        except Exception as e:
            s = {'error': str(e)[:200]}
        stats[f] = s
        print(f, s, flush=True)
    tag = 'all' if len(names)>20 else 'sample'
    json.dump(stats, open(os.path.join(HERE, f'mask_stats_{tag}_{names[0][:3]}.json'), 'w'))
