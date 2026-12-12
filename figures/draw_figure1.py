"""Explicit vector construction for Reviewer 1 Comment 6.

All coordinates, text, arrows and reference paths are specified below.
The SVG contains no raster images, filters, gradients or generated artwork.
Requires Inkscape for PDF/EPS/EMF and compatibility PNG exports.
"""
from pathlib import Path
import argparse
import hashlib
import json
import subprocess
import xml.etree.ElementTree as ET

NS='http://www.w3.org/2000/svg'
ET.register_namespace('',NS)


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=Path(__file__).resolve().parent/'figures')
    args=parser.parse_args();args.out.mkdir(parents=True,exist_ok=True)
    root=ET.Element(f'{{{NS}}}svg',{'width':'6.9in','height':'3.961111in','viewBox':'0 0 1080 620',
        'version':'1.1','role':'img','aria-labelledby':'title description'})
    ET.SubElement(root,'title',{'id':'title'}).text='Speech transmission chain and reference paths'
    ET.SubElement(root,'desc',{'id':'description'}).text=(
        'Prepared speech passes through approximation-only Haar source coding, BCH encoding, '
        'block interleaving, a BSC or stationary Gilbert-Elliott bit channel, inverse interleaving, '
        'BCH decoding and waveform reconstruction. Dashed reference paths carry clean speech '
        'and the quantized source payload to evaluation and noiseless reconstruction.')
    defs=ET.SubElement(root,'defs')
    marker=ET.SubElement(defs,'marker',{'id':'arrow','viewBox':'0 0 10 8','refX':'9','refY':'4',
        'markerWidth':'7','markerHeight':'6','orient':'auto','markerUnits':'strokeWidth'})
    ET.SubElement(marker,'path',{'d':'M 0 0 L 10 4 L 0 8 z','fill':'#000000'})
    ET.SubElement(root,'rect',{'x':'0','y':'0','width':'1080','height':'620','fill':'white'})
    text_nodes=[];blocks=[]

    def text(x,y,value,size=21,bold=False,anchor='middle',id=None,rotate=None):
        attrs={'x':str(x),'y':str(y),'font-family':'Arial, Liberation Sans, sans-serif',
            'font-size':str(size),'fill':'#000000','text-anchor':anchor}
        if bold:attrs['font-weight']='bold'
        if id:attrs['id']=id
        if rotate is not None:attrs['transform']=f'rotate({rotate} {x} {y})'
        el=ET.SubElement(root,'text',attrs);el.text=value;text_nodes.append(value)

    def block(id,x,y,w,h,title,lines,title_size=22.5,body_size=20):
        ET.SubElement(root,'rect',{'id':id,'x':str(x),'y':str(y),'width':str(w),'height':str(h),
            'fill':'white','stroke':'#000000','stroke-width':'1.8'})
        text(x+w/2,y+27,title,title_size,True,id=id+'-title')
        for j,line in enumerate(lines):text(x+w/2,y+53+24*j,line,body_size,id=id+f'-line-{j+1}')
        blocks.append(dict(id=id,x=x,y=y,width=w,height=h,title=title,lines=lines))

    def arrow(path,dashed=False,id=None):
        a={'d':path,'fill':'none','stroke':'#000000','stroke-width':'1.8','marker-end':'url(#arrow)',
            'stroke-linecap':'butt','stroke-linejoin':'miter'}
        if dashed:a['stroke-dasharray']='7 5'
        if id:a['id']=id
        ET.SubElement(root,'path',a)

    text(50,52,'Transmitter',23,True,'start')
    text(50,252,'Channel and receiver',23,True,'start')
    xs=[50,300,550,800];w=220;h=120
    block('prepare',xs[0],70,w,h,'Speech preparation',
        ['8 kHz; 5 s','Zero mean; peak 0.95','Clean waveform x[n]'])
    block('source',xs[1],70,w,h,'Haar source coding',
        ['Level-1 approximation','8-bit two’s complement','32 kbit/s source stream'])
    block('bch-encode',xs[2],70,w,h,'BCH encoder',
        ['BCH(31,16,7), t = 3','Systematic; rate 16/31','62 kbit/s coded stream'])
    block('interleave',xs[3],70,w,h,'Block interleaver',
        ['D × 31 bit matrix','Rows in; columns out','D = 1, 4, 16, 64'])
    block('channel',xs[3],270,w,h,'BSC / GE channel',
        ['Matched mean BER','GE: L = 4, 16, 64','Bit-domain error model'])
    block('deinterleave',xs[2],270,w,h,'Inverse interleaver',
        ['Inverse D × 31 mapping','Restore word order'])
    block('bch-decode',xs[1],270,w,h,'BCH decoder',
        ['Syndrome lookup; t = 3','Bounded-distance rule','Discard tail padding'])
    block('reconstruct',xs[0],270,w,h,'Source decoder',
        ['Inverse quantization','Zero Haar details','Received waveform y[n]'])
    block('evaluation',50,470,470,110,'Waveform evaluation',
        ['Clean x[n], received y[n], source-only x₀[n]',
         'MSE; reconstruction SNR; SegSNR; STOI'],body_size=20)
    block('noiseless',600,470,420,110,'Noiseless source reconstruction',
        ['Same quantized source payload','No channel errors; reference x₀[n]'],body_size=20)
    for left,right in zip(xs[:-1],xs[1:]):arrow(f'M {left+w} 130 H {right}')
    arrow('M 910 190 V 270',id='channel-entry')
    for right,left in zip(xs[:0:-1],xs[-2::-1]):arrow(f'M {right} 330 H {left+w}')
    arrow('M 285 130 V 28 H 22 V 525 H 50',True,'clean-reference')
    arrow('M 535 130 V 28 H 1050 V 525 H 1020',True,'noiseless-bypass')
    arrow('M 160 390 V 470',True,'received-evaluation')
    arrow('M 600 525 H 520',True,'noiseless-evaluation')
    for x in [285,535]:ET.SubElement(root,'circle',{'cx':str(x),'cy':'130','r':'3.1','fill':'black'})
    text(150,16,'Clean reference',18.5)
    text(790,16,'Quantized payload bypass',18.5)
    text(191,426,'y[n]',20)
    text(560,514,'x₀[n]',20)
    text(540,610,'Solid: transmission and reconstruction. Dashed: reference and evaluation paths.',19.5)
    svg=args.out/'Figure_1_Workflow.svg'
    ET.ElementTree(root).write(svg,encoding='utf-8',xml_declaration=True)
    # Plain SVG text remains editable. Exported PDF keeps embedded fonts;
    # EPS/EMF are submission and document-compatibility vector formats.
    exports={}
    for typ in ['pdf','eps','emf']:
        path=svg.with_suffix('.'+typ)
        cmd=['inkscape',str(svg),'--export-area-page','--export-type='+typ,'--export-filename='+str(path)]
        p=subprocess.run(cmd,capture_output=True,text=True)
        if p.returncode or not path.exists():raise RuntimeError(f'{typ} export failed: {p.stdout} {p.stderr}')
        exports[typ]=dict(path=str(path),bytes=path.stat().st_size)
    png=svg.with_suffix('.png')
    subprocess.run(['inkscape',str(svg),'--export-area-page','--export-dpi=600',
        '--export-type=png','--export-filename='+str(png)],check=True,capture_output=True)
    exports['png']=dict(path=str(png),bytes=png.stat().st_size,role='Compatibility preview only; vector SVG/EMF embedded in Word')
    (args.out/'figure1_construction.json').write_text(json.dumps(dict(
        construction='Explicit manually specified SVG primitives and editable text; deterministic code-assisted drawing',
        width_in=6.9,height_in=3.961111,viewbox=[0,0,1080,620],blocks=blocks,
        text=text_nodes,no_raster_images=True,no_gradients=True,no_filters=True,
        svg_sha256=hashlib.sha256(svg.read_bytes()).hexdigest(),exports=exports),indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(exports,indent=2))


if __name__=='__main__':main()
