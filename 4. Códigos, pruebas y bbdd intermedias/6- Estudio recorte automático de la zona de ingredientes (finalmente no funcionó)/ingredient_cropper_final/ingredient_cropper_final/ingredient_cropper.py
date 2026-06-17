#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
Recorte automático de zonas de ingredientes en etiquetas de cosméticos.

Versión 5: enfoque conservador y ensemblado.
- NO binariza destructivamente antes de detectar: genera varias vistas para OCR/mascaras, pero recorta sobre color.
- Orientación gruesa 0/90/180/270 por OCR rápido + geometría de líneas.
- Detección por mezcla de anclas multilingües, vocabulario INCI y bloques de texto densos.
- Binarización y deskew fino solo como salidas auxiliares/conservadoras, no como única base de detección.

Uso:
    python ingredient_cropper.py --input fotos --output salida

Requisitos:
    pip install opencv-python pillow pytesseract pandas numpy
    tesseract instalado en el sistema.
"""
from __future__ import annotations
import argparse, re, math, json, csv, sys, os
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import List, Tuple, Optional, Dict, Any
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageOps, ImageDraw, ImageFont
import pytesseract

IMAGE_EXTS={'.jpg','.jpeg','.png','.webp','.bmp','.tif','.tiff'}
ANCHOR_RE=re.compile(r"\b(ingredients?|ingredientes?|ingr[eé]dients?|inci|composition|composici[oó]n|composi[cç][aã]o|composizione|bestandteile|ingredients?/ingredientes?|ingredientes?/ingredients?)\b",re.I)
NEGATIVE_RE=re.compile(r"\b(barcode|ean|batch|lot|lote|ref|qr|www|http|ml|fl\.?\s*oz|12m|6m|pa[o0]|made in|fabricado|distributed|warning|avoid contact|modo de empleo|directions|use|usage|dermatologically|tested|tested on animals)\b", re.I)
ING_STEMS='''
aqua water glycerin glycerine sodium chloride parfum fragrance alcohol denat linalool limonene citral citronellol geraniol benzyl benzoate sorbate acid extract oil butter cetearyl cetyl stearyl glycol dimethicone silicone tocopherol phenoxyethanol caprylyl coco cocamidopropyl betaine laureth sulfate carbonate hydroxide polyquaternium methyl ethyl butyl salicylate hexyl cinnamal hydroxycitronellal isoeugenol eugenol coumarin alpha isomethyl ionone panthenol allantoin urea niacinamide keratin argania prunus dulcis aloe barbadensis helianthus seed kernel leaf fruit lavandula officinalis mentha piperita ricinus communis cera beeswax hydrogenated castor peg ci titanium dioxide mica oxide butane propane isobutane xanthan carbomer arginine disodium edta potassium lactate glyceryl stearate palmitate myristate triglyceride capric caprylic hydroxy benzoic olea europaea cocos nucifera shea vitellaria avocado persea gratissima chamomilla recutita rosa canina calendula officinalis avena sativa glycine soja lactic glycolic malic salicylic hyaluronic ascorbic retinol tocopheryl acetate sodium hyaluronate sodium hydroxymethylglycinate ammonium acrylates copolymer acrylate crosspolymer piroctone olamine cocamide dea mea tea peg-40 hydrogenated castor oil polysorbate sorbitan olivate xanthan gum sodium benzoate potassium sorbate dehydroacetic benzyl alcohol dehydroxanthan ethylhexylglycerin caprylhydroxamic tetrasodium glutamate diacetate citronellyl methylisothiazolinone methylchloroisothiazolinone propylene glycol paraffinum liquidum petrolatum lanolin allantoin bisabolol menthol limonene linalool citronellol geraniol eugenol cinnamal farnesol benzyl salicylate benzyl cinnamate benzyl benzoate benzyl alcohol amyl cinnamal anise alcohol butylphenyl methylpropional hydroxyisohexyl cyclohexene carboxaldehyde hexyl cinnamal hydroxycitronellal alpha-isomethyl ionone coumarin evernia prunastri atranol chloroatranol
'''.split()
ING_RE=re.compile(r"("+"|".join(re.escape(x) for x in sorted(set(ING_STEMS), key=len, reverse=True))+r")", re.I)

@dataclass
class Word:
    text:str; conf:float; x:float; y:float; w:float; h:float; block:int; par:int; line:int
    @property
    def x2(self): return self.x+self.w
    @property
    def y2(self): return self.y+self.h

@dataclass
class Line:
    text:str; conf:float; x:float; y:float; x2:float; y2:float; words:int; anchor:int; ing:int; sep:int; key:Tuple[int,int,int]
    @property
    def w(self): return self.x2-self.x
    @property
    def h(self): return self.y2-self.y

@dataclass
class Candidate:
    box:Tuple[int,int,int,int]
    source:str
    base_score:float=0.0
    ocr_text:str=''
    anchor:int=0
    ing:int=0
    words:int=0
    sep:int=0
    neg:int=0
    digit_ratio:float=0.0
    barcode_penalty:float=0.0
    visual_lines:int=0
    final_score:float=0.0
    quality:str='REVIEW'


def natural_key(p:Path): return [int(t) if t.isdigit() else t.lower() for t in re.split(r'(\d+)', p.name)]
def iter_images(path:Path):
    if path.is_file() and path.suffix.lower() in IMAGE_EXTS: return [path]
    return sorted([p for p in path.rglob('*') if p.suffix.lower() in IMAGE_EXTS], key=natural_key)
def load_bgr(path:Path)->np.ndarray:
    im=ImageOps.exif_transpose(Image.open(path)).convert('RGB')
    return cv2.cvtColor(np.array(im), cv2.COLOR_RGB2BGR)
def rotate90(arr,deg:int):
    if deg==0: return arr
    if deg==90: return cv2.rotate(arr, cv2.ROTATE_90_CLOCKWISE)
    if deg==180: return cv2.rotate(arr, cv2.ROTATE_180)
    if deg==270: return cv2.rotate(arr, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(deg)
def resize_max(arr, max_side:int):
    h,w=arr.shape[:2]; scale=min(1.0, max_side/max(h,w))
    if scale<1:
        return cv2.resize(arr,(max(1,int(w*scale)),max(1,int(h*scale))),interpolation=cv2.INTER_AREA), scale
    return arr.copy(), 1.0
def gray_variants(bgr):
    gray=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe=cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8,8)).apply(gray)
    # Normalización suave de fondo. No se usa sola para recortar; solo como vista OCR alternativa.
    k=max(31, int(min(gray.shape)*0.055)|1)
    bg=cv2.GaussianBlur(gray,(k,k),0)
    norm=cv2.divide(gray,bg,scale=255)
    norm=cv2.createCLAHE(clipLimit=1.7,tileGridSize=(8,8)).apply(norm)
    return {'raw':gray,'clahe':clahe,'norm':norm}

def ocr_df_from_gray(gray, lang='eng', psm=11, timeout=4):
    try:
        return pytesseract.image_to_data(Image.fromarray(gray), lang=lang,
            config=f'--oem 3 --psm {psm} -c preserve_interword_spaces=1',
            output_type=pytesseract.Output.DATAFRAME, timeout=timeout)
    except Exception:
        return pd.DataFrame()

def words_from_df(df)->List[Word]:
    if df is None or df.empty or 'text' not in df: return []
    df=df.dropna(subset=['text']).copy()
    if df.empty: return []
    df['text']=df['text'].astype(str)
    df['conf']=pd.to_numeric(df.get('conf',-1), errors='coerce').fillna(-1)
    out=[]
    for _,r in df.iterrows():
        txt=str(r.get('text','')).strip()
        if len(txt)<1: continue
        conf=float(r.get('conf',-1))
        if conf<0 and len(txt)<3: continue
        try:
            x=float(r['left']); y=float(r['top']); w=float(r['width']); h=float(r['height'])
            if w<=0 or h<=0: continue
        except Exception: continue
        out.append(Word(txt, conf, x,y,w,h,int(r.get('block_num',0)),int(r.get('par_num',0)),int(r.get('line_num',0))))
    return out

def group_lines(words:List[Word])->List[Line]:
    groups={}
    for w in words:
        # words with confidence <= 5 are often noise unless they contain ingredient anchor
        if w.conf < 5 and not ANCHOR_RE.search(w.text): continue
        groups.setdefault((w.block,w.par,w.line),[]).append(w)
    lines=[]
    for key,ws in groups.items():
        if not ws: continue
        txt=' '.join(w.text for w in sorted(ws,key=lambda z:z.x))
        xs=[w.x for w in ws]; ys=[w.y for w in ws]; x2=[w.x2 for w in ws]; y2=[w.y2 for w in ws]
        good=[max(0,w.conf) for w in ws if w.conf>=0]
        conf=sum(good)/len(good) if good else 0
        lines.append(Line(txt, conf, min(xs), min(ys), max(x2), max(y2), len(ws), len(ANCHOR_RE.findall(txt)), len(ING_RE.findall(txt)), txt.count(',')+txt.count(';'), key))
    return sorted(lines,key=lambda l:(l.y,l.x))

def text_metrics_from_words(words:List[Word])->Dict[str,float]:
    valid=[w for w in words if w.conf>10 and len(w.text)>=2]
    txt=' '.join(w.text for w in valid)
    n=len(valid); mean=sum(max(0,w.conf) for w in valid)/n if n else 0
    return dict(n=n,mean=mean,anchor=len(ANCHOR_RE.findall(txt)),ing=len(ING_RE.findall(txt)),sep=txt.count(',')+txt.count(';'),txt=txt[:400])

def orientation_score(bgr_small)->Tuple[int, str, Dict[int,Dict[str,Any]]]:
    # Orientación gruesa: se elige la rotación que más texto químico legible produce.
    details={}
    best=(0,-1,'raw')
    for deg in (0,90,180,270):
        r=rotate90(bgr_small,deg)
        # raw suele ser más estable; clahe solo si raw no lee nada.
        local=[]
        for mode,gray in list(gray_variants(r).items())[:2]:
            df=ocr_df_from_gray(gray, lang='eng', psm=11, timeout=3)
            ws=words_from_df(df); m=text_metrics_from_words(ws)
            # No dejar que un bloque de números/barcode gane: prima vocabulario y comas.
            score=m['n']*m['mean']/15 + 130*m['anchor'] + 16*m['ing'] + 3*min(m['sep'],25)
            if m['n']<4: score*=0.5
            local.append((score,mode,m))
        score,mode,m=max(local,key=lambda x:x[0]) if local else (0,'raw',{})
        details[deg]={'score':round(score,2),'mode':mode,**m}
        if score>best[1]: best=(deg,score,mode)
    # Si todas las puntuaciones son flojas, preferimos no rotar por no hacer daño.
    if best[1] < 40:
        return 0, 'low_conf_keep_original', details
    # Si 0º está cerca del mejor, también mantenemos original para evitar rotaciones falsas.
    if details.get(0,{}).get('score',0) >= best[1]*0.82:
        return 0, 'original_close_to_best', details
    return best[0], f'ocr_best_{best[2]}', details

def make_text_mask(bgr)->np.ndarray:
    gray=cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    clahe=cv2.createCLAHE(2.0,(8,8)).apply(gray)
    # Texto oscuro sobre claro: blackhat. Texto claro sobre oscuro: tophat. Añadimos bordes suaves.
    h,w=gray.shape
    kx=max(7,int(w*0.012)|1); ky=max(3,int(h*0.004)|1)
    rect=cv2.getStructuringElement(cv2.MORPH_RECT,(kx,ky))
    black=cv2.morphologyEx(clahe, cv2.MORPH_BLACKHAT, rect)
    top=cv2.morphologyEx(clahe, cv2.MORPH_TOPHAT, rect)
    comb=cv2.max(black, top)
    # Threshold por percentil para no reventar fondos con textura.
    th=max(12, np.percentile(comb, 88))
    mask=(comb>th).astype(np.uint8)*255
    # Complemento con adaptive suave, normal e invertido.
    block=max(31,int(min(h,w)*0.035)|1); block=min(block,91)
    ad1=cv2.adaptiveThreshold(clahe,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,block,13)
    ad2=cv2.adaptiveThreshold(clahe,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,block,13)
    # Solo conservar trazos pequeños; evitamos grandes masas de fondo.
    mask=cv2.bitwise_or(mask, cv2.bitwise_or(ad1,ad2))
    # Quita ruido mínimo.
    mask=cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((2,2),np.uint8), iterations=1)
    return mask

def line_boxes_from_mask(mask)->List[Tuple[int,int,int,int]]:
    h,w=mask.shape
    # Agrupa caracteres en líneas horizontales.
    kx=max(13,int(w*0.035)); ky=max(2,int(h*0.004))
    close=cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_RECT,(kx,ky)), iterations=1)
    # Une líneas cercanas dentro de un párrafo, pero conserva estructura.
    contours,_=cv2.findContours(close, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    boxes=[]
    for c in contours:
        x,y,bw,bh=cv2.boundingRect(c)
        if bw < max(18,w*0.025) or bh < 3: continue
        if bh > h*0.18 and bw < w*0.2: continue # barras verticales / dedos
        if bw/bh < 1.6: continue
        if bw>w*0.98 or bh>h*0.40: continue
        area=cv2.contourArea(c)
        boxes.append((x,y,x+bw,y+bh))
    return sorted(boxes,key=lambda b:(b[1],b[0]))

def merge_boxes(boxes:List[Tuple[int,int,int,int]], pad=0):
    if not boxes: return None
    return (max(0,int(min(b[0] for b in boxes)-pad)), max(0,int(min(b[1] for b in boxes)-pad)), int(max(b[2] for b in boxes)+pad), int(max(b[3] for b in boxes)+pad))

def iou_like(a,b):
    ax1,ay1,ax2,ay2=a; bx1,by1,bx2,by2=b
    ix=max(0,min(ax2,bx2)-max(ax1,bx1)); iy=max(0,min(ay2,by2)-max(ay1,by1))
    inter=ix*iy
    if inter==0: return 0
    return inter/min((ax2-ax1)*(ay2-ay1),(bx2-bx1)*(by2-by1))

def add_candidate(cands, box, source, base=0, shape=None):
    if box is None: return
    x1,y1,x2,y2=map(int,box)
    if shape is not None:
        h,w=shape[:2]
        x1=max(0,min(w-1,x1)); x2=max(0,min(w,x2)); y1=max(0,min(h-1,y1)); y2=max(0,min(h,y2))
    if x2-x1<20 or y2-y1<10: return
    b=(x1,y1,x2,y2)
    for c in cands:
        if iou_like(c.box,b)>0.82:
            if base>c.base_score: c.base_score=base; c.source += '+'+source
            return
    cands.append(Candidate(b,source,base))

def candidates_from_ocr_lines(lines:List[Line], shape)->List[Candidate]:
    h,w=shape[:2]
    c=[]
    if not lines: return c
    med_h=np.median([l.h for l in lines if l.h>2]) if lines else max(8,h*0.015)
    pad=int(max(8,med_h*1.4))
    # 1. Desde línea ancla hacia abajo y líneas cercanas.
    for i,l in enumerate(lines):
        if l.anchor or re.search(r'ingredient|ingred|composition|inci', l.text, re.I):
            selected=[l]
            x1,x2=l.x,l.x2
            last_bottom=l.y2
            for m in lines[i+1:]:
                if len(selected) >= 8: break
                if m.y - last_bottom > max(2.6*med_h, h*0.036): break
                # Cortar cuando tras una lista de ingredientes aparecen URL, teléfonos, reciclaje, lote, ml, etc.
                if len(selected) >= 3 and NEGATIVE_RE.search(m.text): break
                overlap=max(0,min(x2,m.x2)-max(x1,m.x))/max(1,min(x2-x1,m.x2-m.x))
                if overlap>0.10 or m.ing>0 or m.sep>0:
                    selected.append(m); x1=min(x1,m.x); x2=max(x2,m.x2); last_bottom=max(last_bottom,m.y2)
            # Si el ancla está al final de frase, añadir líneas justo anteriores.
            for m in reversed(lines[:i]):
                if l.y - m.y2 > max(2.5*med_h, h*0.035): break
                overlap=max(0,min(x2,m.x2)-max(x1,m.x))/max(1,min(x2-x1,m.x2-m.x))
                if overlap>0.2 and (m.ing>0 or m.sep>0 or len(selected)<3): selected.insert(0,m)
            box=merge_boxes([(s.x,s.y,s.x2,s.y2) for s in selected], pad=pad)
            add_candidate(c, box, 'ocr_anchor', 250+25*sum(s.ing for s in selected), shape)
    # 2. Ventanas de líneas con vocabulario químico/comas.
    sorted_lines=sorted(lines,key=lambda l:l.y)
    n=len(sorted_lines)
    for i in range(n):
        selected=[]; ing=sep=anch=0; x1=1e9; x2=0; last=None
        for j in range(i,min(n,i+18)):
            l=sorted_lines[j]
            if last is not None and l.y-last.y2>max(3.0*med_h,h*0.055): break
            # Evita líneas aisladas de fecha/lote sin vocabulario
            if l.ing==0 and l.sep==0 and l.anchor==0 and len(selected)==0:
                continue
            selected.append(l); ing+=l.ing; sep+=l.sep; anch+=l.anchor; x1=min(x1,l.x); x2=max(x2,l.x2); last=l
            if len(selected)>=2 and (ing>=2 or sep>=2 or anch>0):
                base=80+22*ing+8*sep+150*anch+4*len(selected)
                box=merge_boxes([(s.x,s.y,s.x2,s.y2) for s in selected],pad=pad)
                add_candidate(c, box, 'ocr_inci_window', base, shape)
    # 3. Párrafos densos de OCR, aunque no haya vocabulario INCI reconocible.
    # Esto recupera etiquetas borrosas o idiomas que Tesseract no lee bien, evitando elegir solo una palabra suelta.
    blocks=[]
    for l in sorted_lines:
        if l.w < w*0.08 or l.h < 4: continue
        placed=False
        for bl in blocks:
            bx1,by1,bx2,by2,items=bl
            gap=l.y-by2
            overlap=max(0,min(l.x2,bx2)-max(l.x,bx1))/max(1,min(l.w,bx2-bx1))
            if gap < max(2.7*med_h,h*0.045) and overlap>0.08:
                bl[0]=min(bx1,l.x); bl[1]=min(by1,l.y); bl[2]=max(bx2,l.x2); bl[3]=max(by2,l.y2); items.append(l); placed=True; break
        if not placed:
            blocks.append([l.x,l.y,l.x2,l.y2,[l]])
    for bx1,by1,bx2,by2,items in blocks:
        if len(items)>=4:
            text=' '.join(it.text for it in items)
            # Evita bloques claramente de instrucciones/marketing si no traen señales químicas.
            base=45+8*len(items)+14*sum(it.ing for it in items)+5*sum(it.sep for it in items)+120*sum(it.anchor for it in items)
            if NEGATIVE_RE.search(text) and sum(it.ing for it in items)<2 and sum(it.anchor for it in items)==0:
                base-=30
            add_candidate(c, merge_boxes([(it.x,it.y,it.x2,it.y2) for it in items], pad=pad), 'ocr_dense_paragraph', base, shape)
    return c

def candidates_from_mask(bgr)->List[Candidate]:
    h,w=bgr.shape[:2]
    mask=make_text_mask(bgr)
    lines=line_boxes_from_mask(mask)
    c=[]
    if not lines: return c
    # Agrupar líneas en bloques por cercanía vertical y solape horizontal.
    blocks=[]
    for b in lines:
        x1,y1,x2,y2=b; placed=False
        for bl in blocks:
            bx1,by1,bx2,by2,items=bl
            gap=y1-by2
            overlap=max(0,min(x2,bx2)-max(x1,bx1))/max(1,min(x2-x1,bx2-bx1))
            if gap < max(18,h*0.035) and overlap>0.05:
                bl[0]=min(bx1,x1); bl[1]=min(by1,y1); bl[2]=max(bx2,x2); bl[3]=max(by2,y2); items.append(b); placed=True; break
        if not placed: blocks.append([x1,y1,x2,y2,[b]])
    for bx1,by1,bx2,by2,items in blocks:
        if len(items)<2: continue
        bw=bx2-bx1; bh=by2-by1
        if bw< w*0.08 or bh<h*0.025: continue
        # Penalizar bloques de solo barcode: muy alto/bajo, muchas líneas verticales no generan muchas cajas horizontales, pero por si acaso.
        base=20+8*len(items)+30*min(1,bw/w)+10*min(1,bh/h)
        add_candidate(c,(bx1-8,by1-8,bx2+8,by2+8),'morph_text_block',base,bgr.shape)
    return c

def ocr_candidate_text(crop_bgr, timeout=2)->Tuple[str,int,float]:
    if crop_bgr.size==0: return '',0,0
    h,w=crop_bgr.shape[:2]
    scale=min(2.5,max(1.0,850/max(h,w)))
    crop=cv2.resize(crop_bgr,(int(w*scale),int(h*scale)),interpolation=cv2.INTER_CUBIC) if scale>1.05 else crop_bgr
    gray=cv2.cvtColor(crop,cv2.COLOR_BGR2GRAY)
    gray=cv2.createCLAHE(2.0,(8,8)).apply(gray)
    try:
        txt=pytesseract.image_to_string(Image.fromarray(gray), lang='eng', config='--oem 1 --psm 6', timeout=timeout)
    except Exception:
        txt=''
    words=re.findall(r"[A-Za-zÀ-ÿ0-9][A-Za-zÀ-ÿ0-9\-\.]{1,}", txt)
    return ' '.join(words)[:1000], len(words), 50.0 if words else 0.0

def barcode_penalty(crop_bgr)->float:
    h,w=crop_bgr.shape[:2]
    if h<8 or w<8: return 0
    gray=cv2.cvtColor(crop_bgr,cv2.COLOR_BGR2GRAY)
    # Detectar barras verticales: gradiente x repetitivo + mucha zona dígitos.
    sx=cv2.Sobel(gray,cv2.CV_32F,1,0,ksize=3)
    sy=cv2.Sobel(gray,cv2.CV_32F,0,1,ksize=3)
    vx=float(np.mean(np.abs(sx))); vy=float(np.mean(np.abs(sy)))+1e-6
    ratio=vx/vy
    # Si es ancho y bajo con muchas barras verticales, probablemente código de barras/fecha.
    pen=0
    if ratio>1.8 and w/h>2.0: pen += min(120,(ratio-1.8)*55)
    # bordes verticales muy regulares
    return pen

def visual_line_count(crop_bgr)->int:
    return len(line_boxes_from_mask(make_text_mask(crop_bgr)))

def evaluate_candidates(cands:List[Candidate], bgr)->List[Candidate]:
    h,w=bgr.shape[:2]
    for cand in cands:
        x1,y1,x2,y2=cand.box
        crop=bgr[y1:y2,x1:x2]
        txt,n,mean=ocr_candidate_text(crop,timeout=2)
        cand.ocr_text=txt
        cand.words=n
        cand.anchor=len(ANCHOR_RE.findall(txt))
        cand.ing=len(ING_RE.findall(txt))
        cand.sep=txt.count(',')+txt.count(';')
        cand.neg=len(NEGATIVE_RE.findall(txt))
        chars=[ch for ch in txt if not ch.isspace()]
        cand.digit_ratio=sum(ch.isdigit() for ch in chars)/len(chars) if chars else 0
        cand.barcode_penalty=barcode_penalty(crop)
        cand.visual_lines=visual_line_count(crop)
        bw=x2-x1; bh=y2-y1
        area_ratio=(bw*bh)/(w*h)
        aspect=bw/max(1,bh)
        # Una zona de ingredientes suele tener comas, vocabulario INCI y/o ancla.
        score=cand.base_score + 180*cand.anchor + 24*cand.ing + 4*min(cand.sep,40) + 3*cand.words + 5*cand.visual_lines
        # Bonifica bloques medianos/anchos, no barras minúsculas ni página completa.
        if 0.015 <= area_ratio <= 0.55: score += 25
        if 1.2 <= aspect <= 9.0: score += 15
        if cand.anchor==0 and cand.ing==0 and cand.sep<2: score -= 90
        if cand.digit_ratio>0.45 and cand.ing<2 and cand.anchor==0: score -= 180*cand.digit_ratio
        score -= cand.barcode_penalty
        # Mucho texto de instrucciones pero sin ingredientes: baja prioridad.
        if cand.neg>=3 and cand.ing<3 and cand.anchor==0: score -= 70
        cand.final_score=round(float(score),2)
        if cand.anchor>0 and (cand.ing>=1 or cand.sep>=2): cand.quality='OK'
        elif cand.ing>=4 and cand.sep>=2: cand.quality='OK'
        elif cand.ing>=2 or cand.anchor>0: cand.quality='CHECK'
        else: cand.quality='REVIEW'
    return sorted(cands,key=lambda c:c.final_score, reverse=True)

def expand_box(box, shape, margin_x=0.035, margin_y=0.06):
    h,w=shape[:2]
    x1,y1,x2,y2=box
    mx=max(8,int((x2-x1)*margin_x)); my=max(8,int((y2-y1)*margin_y))
    return (max(0,x1-mx), max(0,y1-my), min(w,x2+mx), min(h,y2+my))

def estimate_skew_angle(crop_bgr)->Tuple[float,float]:
    # Estimación conservadora mediante líneas horizontales; devuelve ángulo y confianza.
    mask=make_text_mask(crop_bgr)
    h,w=mask.shape
    # Si no hay suficiente texto, no tocar.
    if cv2.countNonZero(mask) < 0.002*h*w: return 0.0,0.0
    edges=cv2.Canny(mask,50,150,apertureSize=3)
    lines=cv2.HoughLinesP(edges,1,np.pi/180,threshold=max(20,int(w*0.08)),minLineLength=max(25,int(w*0.18)),maxLineGap=8)
    if lines is None: return 0.0,0.0
    angles=[]
    for l in lines[:,0,:]:
        x1,y1,x2,y2=map(float,l)
        ang=math.degrees(math.atan2(y2-y1,x2-x1))
        if -15<=ang<=15:
            angles.append(ang)
    if len(angles)<4: return 0.0,len(angles)
    med=float(np.median(angles)); mad=float(np.median(np.abs(np.array(angles)-med)))
    conf=max(0.0,len(angles)-mad)
    if abs(med)<0.8 or abs(med)>10 or mad>5: return 0.0,conf
    return med,conf

def rotate_bound(bgr, angle, border=(255,255,255)):
    h,w=bgr.shape[:2]; c=(w/2,h/2)
    M=cv2.getRotationMatrix2D(c, angle, 1.0)
    cos=abs(M[0,0]); sin=abs(M[0,1])
    nw=int(h*sin+w*cos); nh=int(h*cos+w*sin)
    M[0,2]+=nw/2-c[0]; M[1,2]+=nh/2-c[1]
    return cv2.warpAffine(bgr,M,(nw,nh),flags=cv2.INTER_CUBIC,borderMode=cv2.BORDER_CONSTANT,borderValue=border)

def readable_gray(crop_bgr):
    gray=cv2.cvtColor(crop_bgr,cv2.COLOR_BGR2GRAY)
    clahe=cv2.createCLAHE(2.0,(8,8)).apply(gray)
    return clahe

def binary_readable(crop_bgr):
    # Binarización solo para salida auxiliar. Elige automáticamente polaridad por borde blanco.
    gray=readable_gray(crop_bgr)
    h,w=gray.shape
    block=max(31,int(min(h,w)*0.075)|1); block=min(block,101)
    bw=cv2.adaptiveThreshold(gray,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,block,11)
    border=np.r_[bw[0,:],bw[-1,:],bw[:,0],bw[:,-1]]
    if np.mean(border)<127: bw=255-bw
    # No hacemos opening agresivo: las letras pequeñas se destruyen.
    return bw

def annotate_debug(bgr, cands:List[Candidate], selected:Candidate, lines:List[Line], deg:int, reason:str)->np.ndarray:
    dbg=bgr.copy()
    for l in lines:
        color=(180,180,180)
        if l.anchor: color=(0,255,255)
        elif l.ing>0: color=(0,180,255)
        cv2.rectangle(dbg,(int(l.x),int(l.y)),(int(l.x2),int(l.y2)),color,1)
    for cand in cands[:6]:
        x1,y1,x2,y2=cand.box
        cv2.rectangle(dbg,(x1,y1),(x2,y2),(255,150,0),2)
        cv2.putText(dbg,f'{cand.source[:12]} {cand.final_score:.0f}',(x1,max(15,y1-5)),cv2.FONT_HERSHEY_SIMPLEX,0.45,(255,150,0),1,cv2.LINE_AA)
    x1,y1,x2,y2=selected.box
    cv2.rectangle(dbg,(x1,y1),(x2,y2),(0,0,255),3)
    cv2.putText(dbg,f'SELECT {selected.quality} score={selected.final_score:.0f} rot={deg} {reason[:20]}',(10,25),cv2.FONT_HERSHEY_SIMPLEX,0.65,(0,0,255),2,cv2.LINE_AA)
    return dbg

def process_image(path:Path, out:Path, args)->Dict[str,Any]:
    orig=load_bgr(path)
    small,scale=resize_max(orig,args.proc_max_side)
    deg,reason,ori_details=orientation_score(small) if args.orientation=='auto' else (0,'disabled',{})
    small_r=rotate90(small,deg)
    full_r=rotate90(orig,deg)
    # OCR de líneas en la orientación elegida. No forzamos binarización.
    all_words=[]; best_variant='raw'; best_score=-1; best_lines=[]
    for mode,gray in gray_variants(small_r).items():
        df=ocr_df_from_gray(gray, lang=args.lang_orientation, psm=11, timeout=5)
        ws=words_from_df(df)
        m=text_metrics_from_words(ws)
        score=m['n']*m['mean']/15 + 130*m['anchor'] + 16*m['ing'] + 3*min(m['sep'],30)
        if score>best_score:
            best_score=score; best_variant=mode; all_words=ws; best_lines=group_lines(ws)
    cands=[]
    for c in candidates_from_ocr_lines(best_lines, small_r.shape): add_candidate(cands,c.box,c.source,c.base_score,small_r.shape)
    for c in candidates_from_mask(small_r): add_candidate(cands,c.box,c.source,c.base_score,small_r.shape)
    # Fallback: todo el bloque de líneas con ingredientes si hay palabras sueltas dispersas.
    ing_lines=[l for l in best_lines if l.anchor or l.ing>0 or l.sep>1]
    if len(ing_lines)>=1:
        add_candidate(cands, merge_boxes([(l.x,l.y,l.x2,l.y2) for l in ing_lines],pad=12), 'ocr_all_ing_lines', 100+20*sum(l.ing for l in ing_lines), small_r.shape)
    # Limitar candidatos: el OCR es la parte lenta. Conservamos anclas y los mejores bloques visuales.
    cands=sorted(cands, key=lambda c: (('anchor' in c.source)*10000 + c.base_score), reverse=True)[:18]
    if not cands:
        h,w=small_r.shape[:2]
        add_candidate(cands,(int(w*.08),int(h*.25),int(w*.92),int(h*.75)),'fallback_center',0,small_r.shape)
    cands=evaluate_candidates(cands, small_r)
    selected=cands[0]
    selected.box=expand_box(selected.box, small_r.shape)
    # Si el expand cambia, reevaluación rápida del seleccionado para CSV correcto no necesaria.
    # Mapear caja a imagen completa rotada.
    inv=1/scale
    sx1,sy1,sx2,sy2=selected.box
    fx1,fy1,fx2,fy2=[int(round(v*inv)) for v in (sx1,sy1,sx2,sy2)]
    H,W=full_r.shape[:2]
    fx1=max(0,min(W-1,fx1)); fx2=max(0,min(W,fx2)); fy1=max(0,min(H-1,fy1)); fy2=max(0,min(H,fy2))
    if fx2<=fx1 or fy2<=fy1:
        fx1,fy1,fx2,fy2=0,0,W,H
    crop=full_r[fy1:fy2,fx1:fx2]
    angle,skconf=estimate_skew_angle(crop) if args.deskew!='off' else (0.0,0.0)
    crop_deskew=rotate_bound(crop,-angle) if args.deskew=='auto' and abs(angle)>0.8 and skconf>=4 else crop
    stem=path.stem
    cv2.imwrite(str(out/'crops_color'/f'{stem}_ingredients.jpg'), crop_deskew, [cv2.IMWRITE_JPEG_QUALITY,95])
    cv2.imwrite(str(out/'preprocessed_gray'/f'{stem}_gray.jpg'), readable_gray(crop_deskew), [cv2.IMWRITE_JPEG_QUALITY,95])
    cv2.imwrite(str(out/'binary'/f'{stem}_binary.png'), binary_readable(crop_deskew))
    dbg_small=annotate_debug(small_r,cands,selected,best_lines,deg,reason)
    cv2.imwrite(str(out/'debug'/f'{stem}_debug.jpg'), dbg_small, [cv2.IMWRITE_JPEG_QUALITY,90])
    return {
        'file':path.name,'rotation_deg':deg,'rotation_reason':reason,'ocr_variant':best_variant,
        'quality':selected.quality,'score':selected.final_score,'source':selected.source,
        'small_box':selected.box,'full_box':(fx1,fy1,fx2,fy2),'deskew_angle':round(angle,2),'deskew_conf':round(skconf,2),
        'anchor_hits':selected.anchor,'inci_hits':selected.ing,'words':selected.words,'separators':selected.sep,'negative_hits':selected.neg,
        'digit_ratio':round(selected.digit_ratio,3),'barcode_penalty':round(selected.barcode_penalty,1),'visual_lines':selected.visual_lines,
        'preview_text':selected.ocr_text[:300].replace('\n',' '),
        'orientation_details':json.dumps(ori_details,ensure_ascii=False)[:1000]
    }

def make_contact_sheet(img_paths:List[Path], out_path:Path, title:str, thumb_w=320, thumb_h=220, cols=4):
    font=ImageFont.load_default()
    rows=math.ceil(len(img_paths)/cols); pad=18; label_h=42
    sheet=Image.new('RGB',(cols*(thumb_w+pad)+pad, rows*(thumb_h+label_h+pad)+pad),(255,255,255))
    d=ImageDraw.Draw(sheet)
    d.text((pad,4),title,fill=(0,0,0),font=font)
    for idx,p in enumerate(img_paths):
        r=idx//cols; c=idx%cols; x=pad+c*(thumb_w+pad); y=pad+r*(thumb_h+label_h+pad)+14
        try:
            im=ImageOps.exif_transpose(Image.open(p)).convert('RGB')
            im.thumbnail((thumb_w,thumb_h), Image.Resampling.LANCZOS)
            sheet.paste(im,(x,y))
            d.text((x,y+thumb_h+2),p.name,fill=(0,0,0),font=font)
        except Exception as e:
            d.text((x,y),f'ERR {p.name}: {e}',fill=(255,0,0),font=font)
    sheet.save(out_path,quality=92)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--input',required=True,type=Path)
    ap.add_argument('--output',required=True,type=Path)
    ap.add_argument('--orientation',choices=['auto','none'],default='auto')
    ap.add_argument('--deskew',choices=['auto','off'],default='auto')
    ap.add_argument('--proc-max-side',type=int,default=1100)
    ap.add_argument('--lang-orientation',default='eng')
    ap.add_argument('--worker',action='store_true',help='Procesa una sola imagen. Uso interno para aislar Tesseract por imagen.')
    ap.add_argument('--timeout-per-image',type=int,default=120,help='Timeout en segundos por imagen cuando se procesa una carpeta.')
    args=ap.parse_args()
    out=args.output
    for sub in ['crops_color','preprocessed_gray','binary','debug','records']:
        (out/sub).mkdir(parents=True,exist_ok=True)

    # Aislamiento por imagen: Tesseract/OpenCV pueden degradarse o quedarse colgados tras muchas llamadas.
    # Por eso, al procesar una carpeta se lanza un proceso limpio por imagen.
    if args.input.is_dir() and not args.worker:
        import subprocess, json as _json
        imgs=iter_images(args.input)
        rows=[]
        for i,p in enumerate(imgs,1):
            print(f'[{i}/{len(imgs)}] {p.name}', flush=True)
            cmd=[sys.executable, str(Path(__file__).resolve()), '--input', str(p), '--output', str(out),
                 '--orientation', args.orientation, '--deskew', args.deskew,
                 '--proc-max-side', str(args.proc_max_side), '--lang-orientation', args.lang_orientation,
                 '--worker']
            try:
                cp=subprocess.run(cmd, timeout=args.timeout_per_image, text=True, capture_output=True)
                if cp.stdout.strip(): print(cp.stdout.strip(), flush=True)
                if cp.returncode!=0:
                    print(cp.stderr, file=sys.stderr)
                    rows.append({'file':p.name,'quality':'ERROR','error':cp.stderr[-500:]})
                    continue
            except subprocess.TimeoutExpired:
                print(f'TIMEOUT {p.name}', file=sys.stderr, flush=True)
                rows.append({'file':p.name,'quality':'TIMEOUT'})
                continue
            rec_path=out/'records'/f'{p.stem}.json'
            if rec_path.exists():
                try: rows.append(_json.loads(rec_path.read_text(encoding='utf-8')))
                except Exception as e: rows.append({'file':p.name,'quality':'JSON_ERROR','error':repr(e)})
        # También recoge registros existentes si se relanza parcialmente.
        seen={r.get('file') for r in rows}
        for jf in sorted((out/'records').glob('*.json'),key=natural_key):
            try:
                rr=_json.loads(jf.read_text(encoding='utf-8'))
                if rr.get('file') not in seen: rows.append(rr)
            except Exception: pass
        pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
        make_contact_sheet(sorted((out/'crops_color').glob('*.jpg'),key=natural_key), out/'contact_sheet_crops.jpg', 'Recortes color')
        make_contact_sheet(sorted((out/'binary').glob('*.png'),key=natural_key), out/'contact_sheet_binary.jpg', 'Binarizacion auxiliar')
        make_contact_sheet(sorted((out/'debug').glob('*.jpg'),key=natural_key), out/'contact_sheet_debug.jpg', 'Debug deteccion')
        print('OK',out)
        return

    # Procesamiento directo de archivo individual o worker.
    imgs=iter_images(args.input)
    rows=[]
    for i,p in enumerate(imgs,1):
        print(f'[{i}/{len(imgs)}] {p.name}', flush=True)
        try:
            rec=process_image(p,out,args)
            rows.append(rec)
            (out/'records'/f'{p.stem}.json').write_text(json.dumps(rec,ensure_ascii=False,indent=2),encoding='utf-8')
        except Exception as e:
            print('ERROR',p,e,file=sys.stderr)
            rows.append({'file':p.name,'quality':'ERROR','error':repr(e)})
    pd.DataFrame(rows).to_csv(out/'results.csv',index=False)
    if not args.worker:
        make_contact_sheet(sorted((out/'crops_color').glob('*.jpg'),key=natural_key), out/'contact_sheet_crops.jpg', 'Recortes color')
        make_contact_sheet(sorted((out/'binary').glob('*.png'),key=natural_key), out/'contact_sheet_binary.jpg', 'Binarizacion auxiliar')
        make_contact_sheet(sorted((out/'debug').glob('*.jpg'),key=natural_key), out/'contact_sheet_debug.jpg', 'Debug deteccion')
    print('OK',out)
if __name__=='__main__': main()
