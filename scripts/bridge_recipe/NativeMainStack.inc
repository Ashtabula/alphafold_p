// Experimental public-Core-ML stack extension, included in the retained bridge.
// Only stack entry/exit touch CPU pointers. Stage boundaries retain MLFeatureValue.
#include <mach/mach_time.h>
#include <mutex>

namespace {
static double stackSeconds(uint64_t start) {
    static mach_timebase_info_data_t tb = [] { mach_timebase_info_data_t t; mach_timebase_info(&t); return t; }();
    return (mach_absolute_time()-start)*double(tb.numer)/double(tb.denom)*1e-9;
}
static MLFeatureValue *stackArray(py::handle value) {
    py::array a=py::array::ensure(value, py::array::c_style);
    if (!a || (a.itemsize()!=2 && a.itemsize()!=4) || a.dtype().kind()!='f')
        throw std::runtime_error("Expected contiguous float16/32 array");
    NSMutableArray *shape=[NSMutableArray new];
    for (ssize_t i=0;i<a.ndim();i++) [shape addObject:@(a.shape(i))];
    NSError *error=nil;
    MLMultiArray *native=[[MLMultiArray alloc] initWithShape:shape
        dataType:a.itemsize()==2 ? MLMultiArrayDataTypeFloat16 : MLMultiArrayDataTypeFloat32 error:&error];
    CoreML::Python::Utils::handleError(error);
    // Do not assume native allocation strides. Copy each contiguous source element.
    char *dst=(char *)native.dataPointer; const char *src=(const char *)a.data();
    bool contiguous=true;ssize_t stride=1;
    for(ssize_t d=a.ndim()-1;d>=0;d--) {
        if([native.strides[d] longLongValue]!=stride) contiguous=false;
        stride*=a.shape(d);
    }
    if(contiguous) memcpy(dst,src,a.nbytes());
    else for(ssize_t n=0;n<a.size();n++) {
        ssize_t offset=0,remaining=n;
        for(ssize_t d=a.ndim()-1;d>=0;d--) {
            offset+=(remaining%a.shape(d))*[native.strides[d] longLongValue];remaining/=a.shape(d);
        }
        memcpy(dst+offset*a.itemsize(),src+n*a.itemsize(),a.itemsize());
    }
    return [MLFeatureValue featureValueWithMultiArray:native];
}
class NativeMainStack {
    NSArray<MLModel *> *models;
    NSArray<NSArray<NSDictionary *> *> *weights;
    NSArray<NSArray<MLPredictionOptions *> *> *options;
    bool useBackings;
    std::mutex busy;
public:
    NativeMainStack(py::list paths,py::list layerWeights,bool gpu,bool hints,bool lowPrecision,bool backings):useBackings(backings) {
        @autoreleasepool {
            if(py::len(paths)!=3 || py::len(layerWeights)==0) throw std::runtime_error("Main3 contract required");
            NSMutableArray *loaded=[NSMutableArray new];
            for(size_t s=0;s<3;s++) {
                MLModelConfiguration *config=[MLModelConfiguration new];
                config.computeUnits=(s==1 && !gpu) ? MLComputeUnitsCPUAndNeuralEngine : MLComputeUnitsCPUAndGPU;
                config.allowLowPrecisionAccumulationOnGPU=lowPrecision;
                if(hints) {
                    if(@available(macOS 15.0,*)) {
                        MLOptimizationHints *opt=[MLOptimizationHints new];
                        opt.specializationStrategy=MLSpecializationStrategyFastPrediction;
                        opt.reshapeFrequency=MLReshapeFrequencyHintInfrequent;
                        config.optimizationHints=opt;
                    } else throw std::runtime_error("Optimization hints unavailable");
                }
                std::string path=paths[s].cast<std::string>();NSError *error=nil;
                MLModel *model=[MLModel modelWithContentsOfURL:[NSURL fileURLWithPath:[NSString stringWithUTF8String:path.c_str()]] configuration:config error:&error];
                CoreML::Python::Utils::handleError(error);
                if(!model) throw std::runtime_error("Native model load returned nil");
                [loaded addObject:model];
            }
            models=loaded;
            NSMutableArray *layers=[NSMutableArray new];
            for(auto layer:layerWeights) {
                py::list stages=py::cast<py::list>(layer);
                if(py::len(stages)!=3) throw std::runtime_error("Three weight dictionaries required");
                NSMutableArray *staged=[NSMutableArray new];
                for(auto stage:stages) {
                    NSMutableDictionary *dict=[NSMutableDictionary new];
                    for(auto item:py::cast<py::dict>(stage)) {
                        std::string key=py::cast<std::string>(item.first);
                        dict[[NSString stringWithUTF8String:key.c_str()]]=stackArray(item.second);
                    }
                    [staged addObject:[dict copy]];
                }
                [layers addObject:staged];
            }
            weights=layers;
            NSMutableArray *allOptions=[NSMutableArray new];
            // Two slots retain the previous layer's Pair output while writing
            // the next. More per-layer IOSurfaces add no scientific state.
            for(NSUInteger l=0;l<std::min<NSUInteger>(2,weights.count);l++) {
                NSMutableArray *stageOptions=[NSMutableArray new];
                for(NSUInteger s=0;s<3;s++) {
                    MLPredictionOptions *opt=[MLPredictionOptions new];
                    if(backings) {
                        MLMultiArrayConstraint *constraint=models[s].modelDescription.outputDescriptionsByName[@"out"].multiArrayConstraint;
                        NSArray<NSNumber *> *shape=constraint.shape;
                        size_t width=[shape.lastObject unsignedLongLongValue],height=1;
                        for(NSUInteger d=0;d+1<shape.count;d++) height*=[shape[d] unsignedLongLongValue];
                        CVPixelBufferRef pixel=NULL;
                        CVReturn status=CVPixelBufferCreate(kCFAllocatorDefault,width,height,kCVPixelFormatType_OneComponent16Half,
                            (__bridge CFDictionaryRef)@{(id)kCVPixelBufferIOSurfacePropertiesKey:@{}},&pixel);
                        if(status!=kCVReturnSuccess || !pixel) throw std::runtime_error("IOSurface output allocation failed: "+std::to_string(status));
                        MLMultiArray *array=[[MLMultiArray alloc] initWithPixelBuffer:pixel shape:shape];
                        CVPixelBufferRelease(pixel);
                        if(!array) throw std::runtime_error("IOSurface multiarray initialization failed");
                        opt.outputBackings=@{@"out":array};
                    }
                    [stageOptions addObject:opt];
                }
                [allOptions addObject:stageOptions];
            }
            options=allOptions;
        }
    }
    py::dict predict(py::dict entry,int inject) {
        std::unique_lock<std::mutex> lock(busy,std::try_to_lock);
        if(!lock.owns_lock()) throw std::runtime_error("Concurrent use of native stack");
        @autoreleasepool {
            NSMutableDictionary *current=[NSMutableDictionary new];
            for(auto item:entry) {
                std::string name=py::cast<std::string>(item.first);
                current[[NSString stringWithUTF8String:name.c_str()]]=stackArray(item.second);
            }
            if(current.count!=4) throw std::runtime_error("Four stack entry features required");
            std::vector<double> timers; double wall;size_t backingMatches=0;
            {
                py::gil_scoped_release release;
                uint64_t start=mach_absolute_time(); int call=0;
                NSUInteger layerIndex=0;
                for(NSArray *layer in weights) {
                    for(NSUInteger s=0;s<3;s++,call++) {
                        @autoreleasepool {
                            if(call==inject) throw std::runtime_error("Injected native stage failure");
                            NSMutableDictionary *feed=[layer[s] mutableCopy];
                            for(NSString *name in models[s].modelDescription.inputDescriptionsByName) {
                                if(current[name]) feed[name]=current[name];
                            }
                            NSError *error=nil;
                            MLDictionaryFeatureProvider *provider=[[MLDictionaryFeatureProvider alloc] initWithDictionary:feed error:&error];
                            CoreML::Python::Utils::handleError(error);
                            uint64_t tick=mach_absolute_time();
                            MLPredictionOptions *opt=options[layerIndex%options.count][s];
                            id<MLFeatureProvider> output=[models[s] predictionFromFeatures:provider options:opt error:&error];
                            timers.push_back(stackSeconds(tick));
                            CoreML::Python::Utils::handleError(error);
                            MLFeatureValue *value=[output featureValueForName:@"out"];
                            if(!value || value.type!=MLFeatureTypeMultiArray) throw std::runtime_error("Invalid native stage output");
                            if(useBackings && value.multiArrayValue.pixelBuffer==((MLMultiArray *)opt.outputBackings[@"out"]).pixelBuffer) backingMatches++;
                            current[s==2 ? @"pair_act" : @"msa_act"]=value;
                        }
                    }
                    layerIndex++;
                }
                wall=stackSeconds(start);
            }
            // Utils returns owned NumPy copies; no intermediate output conversion.
            py::dict result;
            result["msa_out"]=CoreML::Python::Utils::convertValueToPython(current[@"msa_act"]);
            result["pair_out"]=CoreML::Python::Utils::convertValueToPython(current[@"pair_act"]);
            result["stage_s"]=py::cast(timers);result["native_wall_s"]=wall;
            result["backing_matches"]=backingMatches;
            return result;
        }
    }
};
static void bindNativeMainStack(py::module &m) {
    py::class_<NativeMainStack>(m,"_NativeMainStack")
        .def(py::init<py::list,py::list,bool,bool,bool,bool>())
        .def("predict",&NativeMainStack::predict,py::arg("entry"),py::arg("inject")=-1);
}
}
