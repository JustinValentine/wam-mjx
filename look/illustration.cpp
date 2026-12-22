// Offline orthographic rendering. Trace the same triangle soup once for all palettes.
// Build and run through python -m look.palettes.
#include <algorithm>
#include <cstdlib>
#include <atomic>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdio>
#include <thread>
#include <vector>

struct V {
    float x, y, z;
    float operator[](int k) const {return k==0?x:k==1?y:z;}
    V operator+(V b) const {return {x+b.x,y+b.y,z+b.z};}
    V operator-(V b) const {return {x-b.x,y-b.y,z-b.z};}
    V operator*(float s) const {return {x*s,y*s,z*s};}
};
float dot(V a,V b) {return a.x*b.x+a.y*b.y+a.z*b.z;}
V cross(V a,V b) {return {a.y*b.z-a.z*b.y,a.z*b.x-a.x*b.z,a.x*b.y-a.y*b.x};}
V unit(V a) {return a*(1.f/sqrtf(std::max(1e-24f,dot(a,a))));}
V low(V a,V b) {return {std::min(a.x,b.x),std::min(a.y,b.y),std::min(a.z,b.z)};}
V high(V a,V b) {return {std::max(a.x,b.x),std::max(a.y,b.y),std::max(a.z,b.z)};}
struct Triangle { V a,b,c,na,nb,nc; float material; };
struct Box {
    V lo{100,100,100},hi{-100,-100,-100};
    int first,last,left=-1,right=-1;
};
std::vector<Triangle> triangles;
std::vector<Box> boxes;
int partition_mesh(int first,int last) {
    int i=boxes.size();
    boxes.push_back({});
    Box box;
    box.first=first; box.last=last;
    for(int h=first;h<last;++h) {
        auto &t=triangles[h];
        box.lo=low(box.lo,low(t.a,low(t.b,t.c)));
        box.hi=high(box.hi,high(t.a,high(t.b,t.c)));
    }
    if(last-first>5) {
        V size=box.hi-box.lo;
        int k=size.x>size.y?0:1;
        if(size.z>size[k]) k=2;
        int mid=(first+last)/2;
        std::nth_element(triangles.begin()+first,triangles.begin()+mid,triangles.begin()+last,
           [k](const auto &a,const auto &b){return (a.a+a.b+a.c)[k]<(b.a+b.b+b.c)[k];});
        box.left=partition_mesh(first,mid);
        box.right=partition_mesh(mid,last);
    }
    boxes[i]=box;
    return i;
}
struct Hit {float t,u,v; int index;};
Hit cast(V p,V d,float limit) {
    V inv{1/d.x,1/d.y,1/d.z};
    Hit hit{limit,0,0,-1};
    int stack[64]={0},depth=1;
    while(depth) {
        auto &box=boxes[stack[--depth]];
        float start=0,end=hit.t;
        for(int k=0;k<3;++k) {
            float l=(box.lo[k]-p[k])*inv[k],h=(box.hi[k]-p[k])*inv[k];
            start=std::max(start,std::min(l,h));
            end=std::min(end,std::max(l,h));
        }
        if(start>end) continue;
        if(box.left>=0) {
            stack[depth++]=box.left; stack[depth++]=box.right;
            continue;
        }
        for(int i=box.first;i<box.last;++i) {
            auto &t=triangles[i];
            V e=t.b-t.a,f=t.c-t.a,h=cross(d,f),s=p-t.a;
            float det=dot(e,h);
            if(fabsf(det)<1e-15f) continue;
            float u=dot(s,h)/det;
            if(u<0||u>1) continue;
            V q=cross(s,e);
            float v=dot(d,q)/det;
            if(v<0||u+v>1) continue;
            float z=dot(q,f)/det;
            if(z>1e-6f && z<hit.t) hit={z,u,v,i};
        }
    }
    return hit;
}

float sat(float f) {return std::clamp(f,0.f,1.f);}
float randf(uint32_t &s) {s^=s<<13; s^=s>>17; s^=s<<5; return (s>>8)*5.96046448e-8f;}
constexpr V up{0,0,1};
V eye=unit({.51f,-.79f,.36f}), right=unit(cross(up,eye)), vertical=cross(eye,right);
V key=unit(eye*.55f+vertical*.94f-right*.65f);
V rim=unit(eye*(-.62f)+vertical*.43f+right*.68f);
V target{.213f,.142f,.965f};
float span=1.14f;
bool white_background=false;
float ground_radius=1.0f;                 // m around the base in which the floor takes shadows
struct Light {int material; float diffuse,specular,edge;};
Light shade(V origin,int samples,float floor,uint32_t &seed) {
    Hit h=cast(origin,eye*(-1),10);
    bool ground=h.index<0;
    V p,n,face;
    int material=-1;
    if(ground) {
        if(white_background || eye.z<=1.e-6f) return {-1,1,0,1};
        p=origin-eye*((origin.z-floor)/eye.z); n=face=up;
        if(dot(p,p)-p.z*p.z>ground_radius*ground_radius) return {-1,1,0,1};
    } else {
        auto &t=triangles[h.index];
        p=origin-eye*h.t; material=int(t.material);
        n=unit(t.na*(1-h.u-h.v)+t.nb*h.u+t.nc*h.v);
        face=unit(cross(t.b-t.a,t.c-t.a));
        if(dot(face,eye)<0) face=face*(-1);
        if(dot(n,face)<0) n=n*(-1);
    }
    V a=unit(cross(n,fabsf(n.z)<.9f?up:right)),b=cross(n,a);
    float occ=0,shadow=0,phase=randf(seed)*6.2831853f;
    // Offset secondary rays along the smooth normal so the CAD tessellation
    // cannot shadow its own highlight. The primary surface is unchanged.
    V start=p+n*.00036f;
    for(int j=0;j<samples;++j) {
        float r2=(j+randf(seed))/samples;
        float phi=phase+j*2.39996323f;
        float x=sqrtf(r2)*cosf(phi),y=sqrtf(r2)*sinf(phi);
        V dir=a*x+b*y+n*sqrtf(1-r2);
        float distance=cast(start,dir,.32f).t;
        if(distance<.32f) occ+=expf(-distance*14);
        V sun=unit(key+(right*y+vertical*x)*.78f);
        float t=cast(start,sun,ground ? .49f : 1.7f).t;
        shadow+=ground?sat(1-t/.49f):sat((1.7f-t)*8);
    }
    occ/=samples; shadow/=samples;
    if(ground) return {-1,1-.57f*occ-.43f*shadow,0,1};
    float ndv=sat(dot(n,eye)), light=sat((dot(key,n)+.18f)/1.18f);
    float ao=1-.80f*occ;
    float diffuse=(.26f+.19f*n.z+.82f*light*(1-.72f*shadow)+.23f*sat(dot(n,rim))+.13f*ndv)*ao;
    float highlight=powf(sat(dot(n,unit(key+eye))),29)*.18f*(1-shadow);
    highlight+=powf(sat(dot(n,unit(rim+eye))),16)*.27f;
    highlight+=.12f*powf(1-ndv,3)*sat(n.z+.53f);
    return {material,std::max(.055f,diffuse),highlight*ao,1-.28f*powf(1-ndv,6)};
}

template<typename T> void read_data(T *p,size_t count) {
    if(fread(p,sizeof(T),count,stdin)!=count) std::abort();
}
int main(int argc, char **argv) {
    // Camera, then --white (no floor), or for wam_sim.view: --alpha K (no floor) or --shadow K. Those two write
    // 5 bytes a pixel: colour, opacity, and the part of the pixel covered by materials K and up.
    const bool layers = argc==8, shadows = layers && std::strcmp(argv[6], "--shadow")==0;
    white_background = (argc==7 && std::strcmp(argv[6], "--white")==0) || (layers && !shadows);
    const int first = layers ? std::atoi(argv[7]) : 0, bytes = layers ? 5 : 3;
    if (shadows) ground_radius=3.0f;
    if (argc==6 || white_background || layers) {
        float angle=std::atof(argv[1])*.01745329252f;
        eye=unit({cosf(angle),sinf(angle),float(std::atof(argv[2]))});
        right=unit(cross(up,eye));
        vertical=cross(eye,right);
        key=unit(eye*.55f+vertical*.94f-right*.65f);
        rim=unit(eye*(-.62f)+vertical*.43f+right*.68f);
        target=right*std::atof(argv[3])+vertical*std::atof(argv[4]);
        span=std::atof(argv[5]);
    }
    int header[6]; read_data(header,6);
    auto [w,h,ss,samples,count,parts]=header;
    int choices; read_data(&choices,1);
    float floor; read_data(&floor,1);
    triangles.resize(count); read_data(triangles.data(),count);
    std::vector<V> base(choices*parts); read_data(base.data(),base.size());
    partition_mesh(0,count);
    std::vector<unsigned char> result(size_t(choices)*w*h*bytes);
    std::atomic<int> next{0};
    auto worker=[&](){
        std::vector<V> sums(choices);
        for(int row;(row=next++)<h;) {
            for(int x=0;x<w;++x) {
                float cover=0,chosen=0;
                std::fill(sums.begin(),sums.end(),V{});
                uint32_t seed=1+uint32_t(row*w+x)*2654435761u;
                for(int j=0;j<ss;++j) for(int i=0;i<ss;++i) {
                    float dx=(x+(i+.5f)/ss-w*.5f)*span/h;
                    float dy=(h*.5f-row-(j+.5f)/ss)*span/h;
                    auto l=shade(target+eye*3+right*dx+vertical*dy,samples,floor,seed);
                    if(layers && l.material<0) {cover+=1-l.diffuse; continue;}      // a shadow is black, partly opaque
                    cover+=1; chosen+=l.material>=first;
                    for(int k=0;k<choices;++k) {
                        V c=l.material<0?V{1,1,1}:base[k*parts+l.material];
                        V hue=l.material<0?V{.98f,.99f,1}:V{1,1,1};
                        V rgb=(c*l.diffuse+V{.95f,.98f,1}*l.specular)*l.edge;
                        if(l.material<0) rgb=rgb-(V{1,1,1}-hue)*((1-l.diffuse)*2);
                        sums[k]=sums[k]+rgb;
                    }
                }
                if(layers) {
                    auto out=&result[(size_t(row)*w+x)*5];
                    for(int c=0;c<3;++c) out[c]=uint8_t(255*powf(sat(sums[0][c]/std::max(cover,1e-6f)),1/2.2f)+.5f);
                    out[3]=uint8_t(255*sat(cover/(ss*ss))+.5f); out[4]=uint8_t(255*sat(chosen/(ss*ss))+.5f);
                }
                else for(int k=0;k<choices;++k) for(int c=0;c<3;++c)
                    result[((k*h+row)*w+x)*3+c]=uint8_t(255*powf(sat(sums[k][c]/(ss*ss)),1/2.2f)+.5f);
            }
        }
    };
    std::vector<std::thread> threads;
    for(unsigned i=0;i<std::clamp(std::thread::hardware_concurrency(),1u,14u);++i) threads.emplace_back(worker);
    for(auto &t:threads) t.join();
    fwrite(result.data(),1,result.size(),stdout);
}
