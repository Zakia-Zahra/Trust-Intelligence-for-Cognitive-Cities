import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"font.family":"serif"})
BLUE="#1F4E79"; ORANGE="#C55A11"; GREY="#606060"
W,H=4.8,4.2
fig=plt.figure(figsize=(W,H)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,100); ax.set_ylim(0,100); ax.axis("off")
fig.canvas.draw(); R=fig.canvas.get_renderer()
def textbox(cx,cy,txt,fs=6.6,ec="black",fc="white",tc="black",lw=0.9,ls="-",minw=0,minh=0,padx=1.6,pady=1.3):
    t=ax.text(cx,cy,txt,ha="center",va="center",fontsize=fs,color=tc,linespacing=1.25,zorder=3)
    bb=t.get_window_extent(R).transformed(ax.transData.inverted())
    w=max(bb.width+2*padx,minw); h=max(bb.height+2*pady,minh)
    ax.add_patch(FancyBboxPatch((cx-w/2,cy-h/2),w,h,boxstyle="round,pad=0,rounding_size=1.2",ec=ec,fc=fc,lw=lw,ls=ls,zorder=2))
    return cx-w/2,cy-h/2,w,h
def arrow(x1,y1,x2,y2,c=GREY,lw=0.8):
    ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",color=c,lw=lw,mutation_scale=7,shrinkA=0,shrinkB=0),zorder=1)
def line(xs,ys,c=GREY,lw=0.8): ax.plot(xs,ys,color=c,lw=lw,zorder=1)
# input
x,y,w,h=textbox(50,94,"Transaction and its history\n(card, customer, device, e-mail, time)",fs=7.2)
line([50,50],[y,86.5]); line([16.5,66],[86.5,86.5]); arrow(16.5,86.5,16.5,82.6); arrow(66,86.5,66,82.6)
# tier bands
ax.add_patch(FancyBboxPatch((1,41),31,41.5,boxstyle="round,pad=0,rounding_size=1.5",ec=ORANGE,fc="#FBF1EA",lw=0.9,ls="--",zorder=0))
ax.add_patch(FancyBboxPatch((34,41),65,41.5,boxstyle="round,pad=0,rounding_size=1.5",ec=BLUE,fc="#EEF3F8",lw=0.9,zorder=0))
ax.text(16.5,78.8,"Cloud / gateway tier",ha="center",fontsize=6.8,color=ORANGE,weight="bold")
ax.text(66.5,78.8,"Edge tier: light-weight agents (about 1.2 MB)",ha="center",fontsize=6.8,color=BLUE,weight="bold")
for cy,t in [(67,"Explainability agent\nboosted trees\non raw fields + SHAP"),(51,"Global model\nboosted trees on\nall fields and history")]:
    textbox(16.5,cy,t,ec=ORANGE,minw=27,minh=13)
for cx,cy,t in [(50,67,"Behavioral agent\nconsistency with the\ncustomer's history"),(82.5,67,"Device agent\nnew or unusual device\nfor the customer"),
                (50,51,"Context agent\nlocation, distance,\ncontact details"),(82.5,51,"Reputation / graph\nagent: past fraud,\nshared devices")]:
    textbox(cx,cy,t,ec=BLUE,minw=29,minh=13)
# outputs
line([16.5,16.5],[41,36]); line([66,66],[41,36]); line([16.5,66],[36,36]); arrow(50,36,50,32.3)
ax.text(51.5,34.0,"calibrated fraud log-odds from each source",ha="left",va="center",fontsize=6.2,style="italic",color=GREY)
x,y,w,h=textbox(50,26.5,"Learned evidence fusion\nnon-negative weights, fitted once on validation data\n→ calibrated fraud probability and per-source contributions",fs=6.8,ec=BLUE,lw=1.1)
assert abs(y+h-32.3)<1.5, (y+h)
arrow(50,y,50,y-3.2,c=BLUE,lw=1.0)
x2,y2,w2,h2=textbox(50,y-3.2-2.9,"TrustScore = 100 × (1 − P(fraud))",fs=8,ec=BLUE,fc=BLUE,tc="white",pady=1.1)
yb=y2-2.2; line([50,50],[y2,yb],c="black"); line([17,83],[yb,yb],c="black")
for cx,t in [(17,"Allow\n(high TrustScore)"),(50,"Step-up authentication\n(intermediate TrustScore)"),(83,"Block\n(low TrustScore)")]:
    arrow(cx,yb,cx,yb-2.4,c="black"); textbox(cx,yb-2.4-3.6,t,fs=6.6,minw=29,pady=1.0)
fig.savefig("/home/claude/final/figures/fig8_1.pdf",bbox_inches="tight",pad_inches=0.03)
fig.savefig("/tmp/fig8_1_new.png",dpi=300,bbox_inches="tight",pad_inches=0.03)
