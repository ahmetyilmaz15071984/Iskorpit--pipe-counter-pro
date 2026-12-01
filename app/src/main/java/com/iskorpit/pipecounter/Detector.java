package com.iskorpit.pipecounter;

import android.graphics.Bitmap;
import android.graphics.Color;
import org.opencv.android.Utils;
import org.opencv.core.*;
import org.opencv.imgproc.Imgproc;
import ai.onnxruntime.*;
import java.nio.FloatBuffer;
import java.util.*;

final class Detector {
    static final class Pipe {
        float x,y,d,score;
        Pipe(float x,float y,float d,float score){this.x=x;this.y=y;this.d=d;this.score=score;}
    }
    static ArrayList<Pipe> circles(Bitmap b, int min, int max, int sensitivity) {
        Mat rgba=new Mat(),gray=new Mat(),circles=new Mat();
        try {
            Utils.bitmapToMat(b,rgba); Imgproc.cvtColor(rgba,gray,Imgproc.COLOR_RGBA2GRAY);
            Imgproc.GaussianBlur(gray,gray,new Size(5,5),1.3);
            Imgproc.HoughCircles(gray,circles,Imgproc.HOUGH_GRADIENT,1.2,Math.max(8,min*.8),100,sensitivity,Math.max(3,min/2),Math.max(min/2+1,max/2));
            ArrayList<Pipe> out=new ArrayList<>();
            for(int i=0;i<circles.cols();i++){double[] v=circles.get(0,i);if(v!=null&&v.length>=3)out.add(new Pipe((float)v[0],(float)v[1],(float)v[2]*2,1));}
            return merge(out);
        } finally {rgba.release();gray.release();circles.release();}
    }
    // Single-class pipe detector: YOLO26 end-to-end [1,N,6] or raw YOLO [1,5,N].
    static ArrayList<Pipe> yolo(Bitmap b, byte[] model, float threshold) throws Exception {
        OrtEnvironment env=OrtEnvironment.getEnvironment();
        ArrayList<Pipe> out=new ArrayList<>();
        try(OrtSession.SessionOptions opts=new OrtSession.SessionOptions(); OrtSession session=env.createSession(model,opts)){
            String name=session.getInputNames().iterator().next();
            long[] shape=((TensorInfo)session.getInputInfo().get(name).getInfo()).getShape();
            if(shape.length!=4 || (shape[1]!=3 && shape[1]!=-1))throw new IllegalArgumentException("Expected NCHW RGB model");
            int size=shape[2]>0?(int)shape[2]:640;
            if(size<64||size>1536||(shape[3]>0&&shape[3]!=size))throw new IllegalArgumentException("Expected square image input");
            int w=b.getWidth(),h=b.getHeight(),tile=Math.min(size,Math.max(w,h));
            for(int y:starts(h,tile))for(int x:starts(w,tile)){
                int tw=Math.min(tile,w-x),th=Math.min(tile,h-y);
                Bitmap crop=Bitmap.createBitmap(b,x,y,tw,th);
                float scale=Math.min((float)size/tw,(float)size/th);
                int nw=Math.max(1,Math.round(tw*scale)),nh=Math.max(1,Math.round(th*scale));
                Bitmap resized=Bitmap.createScaledBitmap(crop,nw,nh,true);
                int px=(size-nw)/2,py=(size-nh)/2,plane=size*size;
                float[] input=new float[plane*3];Arrays.fill(input,114f/255f);
                int[] pixels=new int[nw*nh];resized.getPixels(pixels,0,nw,0,0,nw,nh);
                for(int j=0;j<nh;j++)for(int i=0;i<nw;i++){int c=pixels[j*nw+i],p=(j+py)*size+i+px;input[p]=Color.red(c)/255f;input[p+plane]=Color.green(c)/255f;input[p+2*plane]=Color.blue(c)/255f;}
                if(resized!=crop&&resized!=b)resized.recycle();if(crop!=b)crop.recycle();
                try(OnnxTensor tensor=OnnxTensor.createTensor(env,FloatBuffer.wrap(input),new long[]{1,3,size,size}); OrtSession.Result result=session.run(Collections.singletonMap(name,tensor))){
                    Object raw=result.get(0).getValue();if(!(raw instanceof float[][][]))throw new IllegalArgumentException("Expected float32 detection output");
                    float[][] rows=((float[][][])raw)[0];if(rows.length==0)continue;
                    if(rows.length==5 && rows[0].length>6){for(int k=0;k<rows[0].length;k++)add(out,rows[0][k]-rows[2][k]/2,rows[1][k]-rows[3][k]/2,rows[0][k]+rows[2][k]/2,rows[1][k]+rows[3][k]/2,rows[4][k],threshold,x,y,px,py,scale,tw,th);}
                    else if(rows[0].length==6){for(float[] r:rows)if(r.length==6 && Math.round(r[5])==0)add(out,r[0],r[1],r[2],r[3],r[4],threshold,x,y,px,py,scale,tw,th);}
                    else if(rows[0].length==5){for(float[] r:rows)add(out,r[0]-r[2]/2,r[1]-r[3]/2,r[0]+r[2]/2,r[1]+r[3]/2,r[4],threshold,x,y,px,py,scale,tw,th);}
                    else throw new IllegalArgumentException("Unsupported output: single-class pipe model required");
                }
            }
        }
        return merge(out);
    }
    private static List<Integer> starts(int length,int tile){ArrayList<Integer> a=new ArrayList<>();int step=Math.max(1,(int)(tile*.75));for(int p=0;;p+=step){int v=Math.min(p,Math.max(0,length-tile));if(a.isEmpty()||a.get(a.size()-1)!=v)a.add(v);if(v+tile>=length)break;}return a;}
    private static void add(ArrayList<Pipe> out,float x1,float y1,float x2,float y2,float score,float threshold,int ox,int oy,int px,int py,float scale,int w,int h){
        if(!Float.isFinite(score)||score<threshold)return;float x=((x1+x2)/2-px)/scale,y=((y1+y2)/2-py)/scale,d=((x2-x1)+(y2-y1))/2/scale;
        if(Float.isFinite(x)&&Float.isFinite(y)&&Float.isFinite(d)&&d>2&&x>=0&&y>=0&&x<w&&y<h)out.add(new Pipe(x+ox,y+oy,d,score));
    }
    static ArrayList<Pipe> merge(ArrayList<Pipe> input){input.sort((a,b)->Float.compare(b.score,a.score));ArrayList<Pipe> kept=new ArrayList<>();for(Pipe p:input){boolean dup=false;for(Pipe q:kept){if(Math.hypot(p.x-q.x,p.y-q.y)<.40*Math.min(p.d,q.d)){dup=true;break;}}if(!dup)kept.add(p);}return kept;}
}
