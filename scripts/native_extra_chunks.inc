// Isolated public Core ML Extra transition / partial OPM native chunk loop.
// Included only in the Stage 2 copy of the bridge, after NativeMainStack.inc.
#include <future>
namespace {
struct ExtraResult {
    id<MLFeatureProvider> output;
    double start,end;
    int stage,chunk;
    size_t matches;
};
static MLMultiArray *extraSurface(NSArray *shape) {
    size_t width=[shape.lastObject unsignedLongLongValue],height=1;
    for(NSUInteger d=0;d+1<shape.count;d++) height*=[shape[d] unsignedLongLongValue];
    CVPixelBufferRef pixel=NULL;
    CVReturn status=CVPixelBufferCreate(kCFAllocatorDefault,width,height,kCVPixelFormatType_OneComponent16Half,
        (__bridge CFDictionaryRef)@{(id)kCVPixelBufferIOSurfacePropertiesKey:@{}},&pixel);
    if(status!=kCVReturnSuccess || !pixel) throw std::runtime_error("Extra IOSurface allocation failed: "+std::to_string(status));
    MLMultiArray *a=[[MLMultiArray alloc] initWithPixelBuffer:pixel shape:shape];CVPixelBufferRelease(pixel);
    if(!a) throw std::runtime_error("Extra IOSurface multiarray failed");return a;
}
static size_t extraOffset(NSArray *shape,NSArray *strides,size_t n) {
    size_t offset=0;
    for(NSInteger d=shape.count-1;d>=0;d--) {size_t dim=[shape[d] unsignedLongLongValue];offset+=(n%dim)*[strides[d] unsignedLongLongValue];n/=dim;}
    return offset;
}
static bool extraContiguous(NSArray *shape,NSArray *strides) {
    size_t stride=1;
    for(NSInteger d=shape.count-1;d>=0;d--) {if([strides[d] unsignedLongLongValue]!=stride)return false;stride*=[shape[d] unsignedLongLongValue];}
    return true;
}
class NativeExtraChunks {
    NSArray<MLModel *> *models;
    NSArray<NSDictionary *> *weights;
    NSArray<NSArray<MLPredictionOptions *> *> *options;
    NSArray<MLMultiArray *> *inputs,*masks;
    std::mutex busy;
    ExtraResult call(int stage,int chunk,int slot,MLFeatureValue *msa,MLFeatureValue *mask,uint64_t origin) {
      @autoreleasepool {
        NSMutableDictionary *feed=[weights[stage] mutableCopy];feed[@"msa_act"]=msa;
        if(stage)feed[@"msa_mask"]=mask;
        NSError *error=nil;MLDictionaryFeatureProvider *provider=[[MLDictionaryFeatureProvider alloc] initWithDictionary:feed error:&error];
        CoreML::Python::Utils::handleError(error);
        MLPredictionOptions *opt=options[slot][stage];double start=stackSeconds(origin);
        id<MLFeatureProvider> out=[models[stage] predictionFromFeatures:provider options:opt error:&error];
        double end=stackSeconds(origin);CoreML::Python::Utils::handleError(error);
        if(!out)throw std::runtime_error("Extra predict returned nil");size_t matches=0;
        for(NSString *name in opt.outputBackings) {
          MLFeatureValue *v=[out featureValueForName:name];
          if(!v || v.multiArrayValue.dataType!=MLMultiArrayDataTypeFloat16)throw std::runtime_error("Extra fp16 output missing");
          if(v.multiArrayValue.pixelBuffer==((MLMultiArray *)opt.outputBackings[name]).pixelBuffer)matches++;
        }
        return {out,start,end,stage,chunk,matches};
      }
    }
public:
    NativeExtraChunks(py::list paths,py::list staged,bool gpu) {
      @autoreleasepool {
        if(py::len(paths)!=3 || py::len(staged)!=3)throw std::runtime_error("Three Extra models/weight maps required");
        NSMutableArray *loaded=[NSMutableArray new],*ws=[NSMutableArray new];
        for(size_t s=0;s<3;s++) {
          MLModelConfiguration *cfg=[MLModelConfiguration new];cfg.computeUnits=(s==0&&!gpu)?MLComputeUnitsCPUAndNeuralEngine:MLComputeUnitsCPUAndGPU;
          if(@available(macOS 15.0,*)) {MLOptimizationHints *h=[MLOptimizationHints new];h.specializationStrategy=MLSpecializationStrategyFastPrediction;h.reshapeFrequency=MLReshapeFrequencyHintInfrequent;cfg.optimizationHints=h;}
          std::string p=paths[s].cast<std::string>();NSError *error=nil;
          MLModel *m=[MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:p.c_str()]] configuration:cfg error:&error];CoreML::Python::Utils::handleError(error);
          if(!m)throw std::runtime_error("Extra model load failed");[loaded addObject:m];
          NSMutableDictionary *w=[NSMutableDictionary new];
          for(auto item:py::cast<py::dict>(staged[s])) {std::string name=py::cast<std::string>(item.first);w[[NSString stringWithUTF8String:name.c_str()]]=stackArray(item.second);}
          [ws addObject:w];
        }
        models=loaded;weights=ws;NSMutableArray *all=[NSMutableArray new],*ins=[NSMutableArray new],*ms=[NSMutableArray new];
        for(int slot=0;slot<2;slot++) {
          [ins addObject:extraSurface(@[@512,@238,@64])];NSError *error=nil;
          MLMultiArray *mask=[[MLMultiArray alloc] initWithShape:@[@512,@238] dataType:MLMultiArrayDataTypeFloat32 error:&error];CoreML::Python::Utils::handleError(error);[ms addObject:mask];
          NSMutableArray *opts=[NSMutableArray new];
          for(int s=0;s<3;s++) {
            MLPredictionOptions *opt=[MLPredictionOptions new];NSMutableDictionary *backings=[NSMutableDictionary new];
            for(NSString *name in models[s].modelDescription.outputDescriptionsByName) {
              MLMultiArrayConstraint *c=models[s].modelDescription.outputDescriptionsByName[name].multiArrayConstraint;
              backings[name]=extraSurface(c.shape);
            }
            opt.outputBackings=backings;[opts addObject:opt];
          }
          [all addObject:opts];
        }
        options=all;inputs=ins;masks=ms;
      }
    }
    py::dict predict(py::array_t<float,py::array::c_style> m,py::array_t<float,py::array::c_style> mask,bool overlap,bool fused,int inject) {
      std::unique_lock<std::mutex> lock(busy,std::try_to_lock);if(!lock.owns_lock())throw std::runtime_error("Concurrent Extra transaction");
      if(m.ndim()!=3 || m.shape(0)!=5120 || m.shape(1)!=238 || m.shape(2)!=64 || mask.ndim()!=2 || mask.shape(0)!=5120 || mask.shape(1)!=238)throw std::runtime_error("Full 5120-row float32 Extra contract required");
      py::array_t<float> mout({5120,238,64}),partial({238,238,128});float *dst=mout.mutable_data(),*sum=partial.mutable_data();
      const float *src=m.data(),*ma=mask.data();size_t mc=512*238*64,pc=238*238*128,kc=512*238;
      std::fill(sum,sum+pc,0.0f);std::vector<ExtraResult> trace;uint64_t origin=mach_absolute_time();
      {
        py::gil_scoped_release release;std::future<ExtraResult> pending;
        auto collect=[&](ExtraResult result) {
          MLMultiArray *p=[result.output featureValueForName:result.stage==2?@"opm_partial":@"out"].multiArrayValue;
          [p getBytesWithHandler:^(const void *bytes,NSInteger size) {
            const __fp16 *data=(const __fp16 *)bytes;bool contiguous=extraContiguous(p.shape,p.strides);
            for(size_t n=0;n<pc;n++)sum[n]+=float(data[contiguous?n:extraOffset(p.shape,p.strides,n)]);
          }];
          trace.push_back(result);
        };
        try {
          for(int k=0;k<10;k++) {
            @autoreleasepool {
              if(k==inject)throw std::runtime_error("Injected Extra chunk error");int slot=k%2;
              MLMultiArray *in=inputs[slot],*mk=masks[slot];
              [in getMutableBytesWithHandler:^(void *bytes,NSInteger size,NSArray<NSNumber *> *strides) {
                __fp16 *ip=(__fp16 *)bytes;bool ic=extraContiguous(in.shape,strides);
                for(size_t n=0;n<mc;n++)ip[ic?n:extraOffset(in.shape,strides,n)]=(__fp16)src[k*mc+n];
              }];
              [mk getMutableBytesWithHandler:^(void *bytes,NSInteger size,NSArray<NSNumber *> *strides) {
                float *mp=(float *)bytes;bool cc=extraContiguous(mk.shape,strides);
                for(size_t n=0;n<kc;n++)mp[cc?n:extraOffset(mk.shape,strides,n)]=ma[k*kc+n];
              }];
              MLFeatureValue *iv=[MLFeatureValue featureValueWithMultiArray:in],*mv=[MLFeatureValue featureValueWithMultiArray:mk];
              ExtraResult t=call(fused?2:0,k,slot,iv,mv,origin);
              MLMultiArray *out=[t.output featureValueForName:fused?@"msa_out":@"out"].multiArrayValue;
              [out getBytesWithHandler:^(const void *bytes,NSInteger size) {
                const __fp16 *op=(const __fp16 *)bytes;bool oc=extraContiguous(out.shape,out.strides);
                for(size_t n=0;n<mc;n++)dst[k*mc+n]=float(op[oc?n:extraOffset(out.shape,out.strides,n)]);
              }];
              if(fused) {collect(t);continue;}
              trace.push_back(t);
              if(pending.valid())collect(pending.get());
              MLFeatureValue *transition=[t.output featureValueForName:@"out"];
              if(overlap)pending=std::async(std::launch::async,[this,k,slot,transition,mv,origin](){return call(1,k,slot,transition,mv,origin);});
              else collect(call(1,k,slot,transition,mv,origin));
            }
          }
          if(pending.valid())collect(pending.get());
        } catch(...) {
          // Drain the owned future before surfacing failure or allowing reuse.
          if(pending.valid()){try{pending.get();}catch(...) {}}
          throw;
        }
      }
      py::list times;size_t matches=0;
      for(auto &r:trace){py::dict d;d["stage"]=r.stage;d["chunk"]=r.chunk;d["start"]=r.start;d["end"]=r.end;times.append(d);matches+=r.matches;}
      py::dict out;out["msa_out"]=mout;out["opm_partial_sum"]=partial;out["trace"]=times;out["backing_matches"]=matches;out["native_wall_s"]=stackSeconds(origin);return out;
    }
};
static void bindNativeExtraChunks(py::module &m) {
    py::class_<NativeExtraChunks>(m,"_NativeExtraChunks").def(py::init<py::list,py::list,bool>())
      .def("predict",&NativeExtraChunks::predict,py::arg("msa"),py::arg("mask"),py::arg("overlap")=false,py::arg("fused")=false,py::arg("inject")=-1);
}
}
