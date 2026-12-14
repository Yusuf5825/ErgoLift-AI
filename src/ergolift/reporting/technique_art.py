"""Original human-proportioned vector art for the application UI."""
from math import hypot

def illustration(kind):
    # Hip, shoulder, near knee/ankle, far knee/ankle, near elbow/hand, far elbow/hand.
    poses={
        'squat': ((92,112),(127,60),(145,127),(118,170),(137,125),(103,170),(145,100),(169,143),(153,99),(191,142)),
        'semi_squat': ((91,101),(142,59),(122,135),(110,170),(113,135),(97,170),(150,100),(169,143),(160,100),(191,142)),
        'stoop': ((82,90),(151,94),(89,132),(92,170),(78,132),(77,170),(154,116),(169,143),(166,118),(191,142)),
    }
    hip,sh,k,a,k2,a2,el,ha,el2,ha2=poses[kind]
    def segment(p,q,w1,w2,color):
        dx,dy=q[0]-p[0],q[1]-p[1]; d=max(1,hypot(dx,dy)); nx,ny=-dy/d,dx/d
        pts=[(p[0]+nx*w1,p[1]+ny*w1),(q[0]+nx*w2,q[1]+ny*w2),(q[0]-nx*w2,q[1]-ny*w2),(p[0]-nx*w1,p[1]-ny*w1)]
        return '<polygon points="'+' '.join(f'{x:.1f},{y:.1f}' for x,y in pts)+f'" fill="{color}"/><circle cx="{q[0]}" cy="{q[1]}" r="{w2}" fill="{color}"/>'
    def shoe(p,c):
        x,y=p; return f'<path d="M{x-8} {y-4} Q{x+1} {y-6} {x+7} {y+1} L{x+20} {y+5} Q{x+24} {y+7} {x+21} {y+11} H{x-10} Q{x-13} {y+8} {x-8} {y-4}Z" fill="{c}"/><path d="M{x-10} {y+10}H{x+21}" stroke="#e5e9e1" stroke-width="3"/>'
    hx,hy=hip; sx,sy=sh; dx,dy=sx-hx,sy-hy; d=hypot(dx,dy); ux,uy=dx/d,dy/d
    # A shaped athletic shirt, bent with the torso, a neck and a human face profile.
    head=(sx+ux*18+5,sy+uy*18-8)
    x,y=head
    parts=[f'<svg viewBox="0 0 250 205" role="img" aria-label="{kind} kaldırma tekniği, iki kol ve iki bacak"><rect x="0" y="0" width="250" height="205" rx="20" fill="#eaf4eb"/><circle cx="126" cy="95" r="72" fill="#dceee0"/><path d="M20 184H230" stroke="#9ebca7" stroke-width="1.5"/><ellipse cx="132" cy="185" rx="91" ry="6" fill="#c4d9ca"/>']
    parts += [segment(hip,k2,14,10,'#354950'),segment(k2,a2,10,6,'#354950'),shoe(a2,'#233841')]
    parts += [segment(sh,el2,9,6,'#b77e5a'),segment(el2,ha2,6,4.5,'#c58b65')]
    parts += [segment(hip,k,16,11,'#213e44'),segment(k,a,11,7,'#213e44'),shoe(a,'#142d35')]
    parts += [segment(hip,sh,17,16,'#257c52'),f'<ellipse cx="{hx}" cy="{hy}" rx="16" ry="12" fill="#257c52"/>',segment(sh,(int(x-3),int(y+8)),8,6,'#d29a72')]
    parts += [f'<path d="M{x-12} {y-9} Q{x-9} {y-18} {x+3} {y-17} Q{x+14} {y-16} {x+15} {y-6} L{x+19} {y+1} L{x+14} {y+4} L{x+12} {y+12} Q{x+2} {y+19} {x-8} {y+10} Z" fill="#dca77f"/><path d="M{x-13} {y+5} Q{x-19} {y-12} {x-5} {y-19} Q{x+13} {y-23} {x+16} {y-6} L{x+7} {y-10} L{x-5} {y-7} L{x-8} {y+4}Z" fill="#283c35"/><circle cx="{x+10}" cy="{y-1}" r="1.3" fill="#26352c"/>']
    parts += [segment(sh,el,10,7,'#dca77f'),segment(sh,(int(sh[0]+.39*(el[0]-sh[0])),int(sh[1]+.39*(el[1]-sh[1]))),12,10,'#3b9b68'),segment(el,ha,7,5,'#dca77f')]
    parts += ['<path d="M165 146L197 139L222 150L189 159Z" fill="#f3c47d"/><path d="M165 146V180L189 187V159Z" fill="#d39a50"/><path d="M189 159L222 150V179L189 187Z" fill="#b97c38"/><path d="M181 142L205 154V165" fill="none" stroke="#f9e3b8" stroke-width="6"/>',f'<ellipse cx="{ha[0]}" cy="{ha[1]+2}" rx="6" ry="8" fill="#dca77f"/><ellipse cx="{ha2[0]}" cy="{ha2[1]+2}" rx="5" ry="6" fill="#c58b65"/>','</svg>']
    return ''.join(parts)
