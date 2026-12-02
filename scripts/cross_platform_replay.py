"""Portable, pickle-free AF2 Mac export and independent stock CUDA replay."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import statistics
import subprocess
import sys
import tempfile
import time

FORMAT = 1
UPSTREAM_COMMIT = "c77e5d2a8961d1a353632c462914ff0a32a950f6"
RESTYPES = "ARNDCQEGHILKMFPSTWYVX"


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1024 * 1024), b""): h.update(block)
    return h.hexdigest()


def save_json(path, value):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n"); tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text())


def feature_digest(features):
    import numpy as np
    h = hashlib.sha256()
    for key, value in sorted(features.items()):
        arr = np.asarray(value); h.update(json.dumps([key, list(arr.shape), arr.dtype.str]).encode())
        if arr.dtype.hasobject: raise ValueError(f"Object feature {key} cannot be exported without pickle")
        if arr.nbytes: h.update(memoryview(np.ascontiguousarray(arr)).cast("B"))
    return h.hexdigest()


def save_npz(path, arrays):
    import numpy as np
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    arrays = {k: np.asarray(v) for k, v in arrays.items()}
    if any(a.dtype.hasobject for a in arrays.values()): raise ValueError("Object arrays are prohibited in replay bundles")
    try:
        with tmp.open("wb") as f: np.savez_compressed(f, **arrays)
        tmp.replace(path)
    finally:
        if tmp.exists(): tmp.unlink()


def load_npz(path):
    import numpy as np
    with np.load(path, allow_pickle=False) as z: return {k: z[k] for k in z.files}


def command(args, cwd=None):
    return subprocess.check_output(args, cwd=cwd, text=True, stderr=subprocess.STDOUT).strip()


def export_input(directory, features, config, report, source_root):
    directory = Path(directory); directory.mkdir(parents=True, exist_ok=False)
    actual = feature_digest(features)
    if actual != report["processed_features_sha256"]: raise ValueError("Processed feature digest mismatch before export")
    save_npz(directory/"processed_features.npz", features)
    save_json(directory/"model_config.json", config.to_dict())
    manifest = {"format": FORMAT, "target": report["input"]["target"], "length": int(report["input"]["length"]), "model": report["model"], "seed": int(report["seed"]), "recycles": int(report["recycles"]), "subbatch": int(report["subbatch"]), "templates": report["templates"], "relaxation": report["relaxation"], "processed_features_sha256": actual, "sequence_sha256": report["input"].get("sequence_sha256"), "msa_sha256": report["input"].get("msa_sha256"), "weights_sha256": report["weights_sha256"], "mac_backend": report["backend"], "mac_precision": report["precision"], "mac_hardware": report["hardware"], "mac_versions": report["versions"], "mac_source_commit": command(["git","rev-parse","HEAD"], source_root), "mac_source_dirty": command(["git","status","--porcelain"], source_root), "files": {name: digest(directory/name) for name in ("processed_features.npz","model_config.json")}}
    save_json(directory/"manifest.json", manifest)
    return manifest


def prediction_arrays(features, pred):
    import numpy as np
    from alphafold.common import protein, residue_constants
    plddt = np.asarray(pred["plddt"])
    prot = protein.from_prediction(features, pred, b_factors=np.repeat(plddt[:,None], residue_constants.atom_type_num, axis=-1))
    arrays = {"atom_positions": np.asarray(prot.atom_positions), "atom_mask": np.asarray(prot.atom_mask), "aatype": np.asarray(prot.aatype), "residue_index": np.asarray(prot.residue_index), "plddt": plddt, "ptm": np.asarray(pred["ptm"]), "pae": np.asarray(pred["predicted_aligned_error"])}
    if not all(np.isfinite(a).all() for a in arrays.values()): raise FloatingPointError("Nonfinite prediction in replay output")
    return arrays, protein.to_pdb(prot)


def export_prediction(directory, features, pred, phase):
    if phase not in ("cold","warm"): raise ValueError("Unknown prediction phase")
    directory = Path(directory); manifest = read_json(directory/"manifest.json")
    arrays, _ = prediction_arrays(features, pred)
    name = f"prediction_{phase}.npz"; save_npz(directory/name, arrays)
    manifest["files"][name] = digest(directory/name)
    save_json(directory/"manifest.json", manifest)


def checked_file(directory, manifest, name):
    p = Path(directory)/name
    if name not in manifest["files"] or not p.is_file() or digest(p) != manifest["files"][name]: raise ValueError(f"Missing or changed replay file: {name}")
    return p


def compare_predictions(mac, cuda):
    """Full-length, corresponding-residue metrics; no outlier rejection."""
    import numpy as np
    for key in ("aatype","residue_index","atom_mask"):
        if not np.array_equal(mac[key],cuda[key]): raise ValueError(f"Mac/CUDA {key} mismatch")
    for key in ("atom_positions","plddt","pae","ptm"):
        if mac[key].shape != cuda[key].shape: raise ValueError(f"Mac/CUDA {key} shape mismatch")
        if not np.isfinite(mac[key]).all() or not np.isfinite(cuda[key]).all(): raise ValueError(f"Nonfinite {key}")
    mask = cuda["atom_mask"] > 0; ca = mask[:,1]
    if int(ca.sum()) < 3: raise ValueError("At least three corresponding CA atoms required")
    x = mac["atom_positions"][ca,1].astype(np.float64); y = cuda["atom_positions"][ca,1].astype(np.float64)
    xc, yc = x.mean(0), y.mean(0); u, _, vh = np.linalg.svd((x-xc).T @ (y-yc)); rot = u @ np.diag([1.,1.,np.linalg.det(u@vh)]) @ vh
    shift = yc-xc@rot; d = np.linalg.norm(x@rot+shift-y, axis=1); all_delta = mac["atom_positions"][mask].astype(np.float64)@rot+shift-cuda["atom_positions"][mask]
    lddt = []
    for lo in range(0,len(y),128):
        a = np.linalg.norm(y[lo:lo+128,None,:]-y[None,:,:],axis=-1); b = np.linalg.norm(x[lo:lo+128,None,:]-x[None,:,:],axis=-1)
        contact = (a > 0) & (a < 15); delta = np.abs(a-b)
        count = contact.sum(axis=1); score = sum(((delta < threshold)&contact).sum(axis=1) for threshold in (.5,1.,2.,4.))
        lddt.extend((score[count>0]/(4*count[count>0])).tolist())
    plddt_delta = mac["plddt"].astype(np.float64)-cuda["plddt"]; pae_delta = mac["pae"].astype(np.float64)-cuda["pae"]
    metrics = {"ca_count":int(ca.sum()),"ca_rmsd_A":float(np.sqrt(np.mean(d*d))),"ca_max_deviation_A":float(d.max()),"all_atom_count":int(mask.sum()),"all_atom_rmsd_A_after_CA_alignment":float(np.sqrt(np.mean(np.sum(all_delta*all_delta,axis=1)))),"all_atom_symmetry_corrected":False,"lddt_ca":float(np.mean(lddt)) if lddt else None,"plddt_mae":float(np.mean(np.abs(plddt_delta))),"plddt_rmse":float(np.sqrt(np.mean(plddt_delta**2))),"plddt_max_abs":float(np.max(np.abs(plddt_delta))),"ptm_abs_difference":abs(float(mac["ptm"])-float(cuda["ptm"])),"pae_mae_A":float(np.mean(np.abs(pae_delta))),"pae_rmse_A":float(np.sqrt(np.mean(pae_delta**2))),"pae_max_abs_A":float(np.max(np.abs(pae_delta))),"tm_score_mac_normalized":None,"tm_score_cuda_normalized":None}
    try:
        from tmtools import tm_align
        seq = "".join(RESTYPES[int(i)] for i in cuda["aatype"][ca]); tm = tm_align(np.ascontiguousarray(x),np.ascontiguousarray(y),seq,seq)
        metrics.update(tm_score_mac_normalized=float(tm.tm_norm_chain1),tm_score_cuda_normalized=float(tm.tm_norm_chain2),tm_score_method="TM-align (tmtools)")
    except (ImportError, ValueError, RuntimeError) as exc:
        metrics["tm_score_unavailable"] = repr(exc)
    return metrics


def run_cuda(bundle, upstream, assets, cache, out, warm_runs):
    import numpy as np
    bundle, upstream, assets, cache, out = map(lambda p: Path(p).expanduser().resolve(), (bundle,upstream,assets,cache,out))
    if warm_runs < 1: raise ValueError("warm_runs must be positive")
    manifest = read_json(bundle/"manifest.json")
    if manifest["format"] != FORMAT or manifest["relaxation"] or manifest["model"] != "model_3_ptm": raise ValueError("Unsupported replay manifest")
    if command(["git","rev-parse","HEAD"],upstream) != UPSTREAM_COMMIT or command(["git","status","--porcelain","--untracked-files=no"],upstream): raise RuntimeError("Reference source must be the clean pinned official AlphaFold commit")
    config_path = checked_file(bundle,manifest,"model_config.json"); features_path = checked_file(bundle,manifest,"processed_features.npz")
    weights = assets/"params"/f"params_{manifest['model']}.npz"
    if digest(weights) != manifest["weights_sha256"]: raise ValueError("Weight SHA256 mismatch")
    os.environ.setdefault("JAX_PLATFORMS","cuda"); os.environ.setdefault("XLA_PYTHON_CLIENT_PREALLOCATE","false"); os.environ.setdefault("JAX_ENABLE_COMPILATION_CACHE","false")
    sys.path.insert(0,str(upstream))
    import tensorflow as tf
    tf.config.set_visible_devices([],"GPU")
    import jax
    import jaxlib
    import haiku
    import ml_collections
    from alphafold.model import data, model
    if not Path(model.__file__).resolve().is_relative_to(upstream): raise RuntimeError("Imported model is not official upstream")
    devices = jax.devices()
    if jax.default_backend() != "gpu" or len(devices) != 1: raise RuntimeError("A single CUDA GPU is required; CPU fallback prohibited")
    gpu = str(devices[0].device_kind)
    if not any(x in gpu.upper() for x in ("A100","T4")): raise RuntimeError(f"Expected A100 or T4, found {gpu}")
    hardware = command(["nvidia-smi","--query-gpu=name,memory.total,driver_version","--format=csv,noheader,nounits"])
    try:
        import importlib.metadata as md
        tm_version = md.version("tmtools")
    except Exception: tm_version = None
    identity = {"format":FORMAT,"reference_commit":UPSTREAM_COMMIT,"processed_features_sha256":manifest["processed_features_sha256"],"model_config_sha256":manifest["files"]["model_config.json"],"weights_sha256":manifest["weights_sha256"],"seed":manifest["seed"],"gpu":gpu,"nvidia_smi":hardware,"jax":jax.__version__,"jaxlib":jaxlib.__version__,"numpy":np.__version__,"haiku":haiku.__version__,"tensorflow":tf.__version__,"python":sys.version,"jax_matmul_precision":str(jax.config.jax_default_matmul_precision),"xla_flags":os.environ.get("XLA_FLAGS",""),"warm_runs":warm_runs}
    cache.mkdir(parents=True,exist_ok=True); key = hashlib.sha256(json.dumps(identity,sort_keys=True).encode()).hexdigest(); ref = cache/key
    features = load_npz(features_path)
    if feature_digest(features) != manifest["processed_features_sha256"]: raise ValueError("Canonical processed features hash mismatch")
    reused = ref.exists()
    if reused:
        receipt = read_json(ref/"reference.json")
        if receipt["identity"] != identity or receipt["status"] != "PASS": raise ValueError("Existing CUDA reference identity/status mismatch")
        for name, sha in receipt["files"].items():
            if digest(ref/name) != sha: raise ValueError(f"Changed cached CUDA file: {name}")
        print(f"Reusing verified CUDA reference: {ref}",flush=True); del features; gc.collect()
    else:
        cfg = ml_collections.ConfigDict(read_json(config_path))
        if int(cfg.model.num_recycle) != manifest["recycles"] or int(cfg.model.global_config.subbatch_size) != manifest["subbatch"]: raise ValueError("Model configuration mismatch")
        t = time.perf_counter(); params = data.get_model_haiku_params(manifest["model"],str(assets)); runner = model.RunModel(cfg,params); load_s = time.perf_counter()-t; del params
        with tempfile.TemporaryDirectory(prefix=".cuda-",dir=cache) as temporary:
            stage = Path(temporary); files = {}; times = []
            for i in range(warm_runs+1):
                phase = "cold" if i == 0 else "warm"
                print(f"{manifest['target']} {gpu}: {phase} {i}/{warm_runs}",flush=True)
                t = time.perf_counter(); pred = runner.predict(features,random_seed=manifest["seed"]); elapsed = time.perf_counter()-t; times.append(elapsed)
                print(f"Prediction {i}: {elapsed:.3f} s",flush=True)
                if i in (0,warm_runs):
                    arrays, pdb = prediction_arrays(features,pred); name = f"prediction_{phase}.npz"; save_npz(stage/name,arrays); files[name]=digest(stage/name)
                    name=f"unrelaxed_{phase}.pdb"; (stage/name).write_text(pdb); files[name]=digest(stage/name); del arrays,pdb
                del pred; gc.collect()
            receipt={"status":"PASS","identity":identity,"target":manifest["target"],"length":manifest["length"],"model_loading_s":load_s,"cold_prediction_s":times[0],"warm_samples_s":times[1:],"warm_prediction_s":statistics.median(times[1:]),"files":files}
            save_json(stage/"reference.json",receipt); stage.rename(ref)
        del runner,features; gc.collect()
    mac_report_path = bundle.parent/"report.json"; mac_report = read_json(mac_report_path) if mac_report_path.is_file() else {}
    if mac_report and mac_report.get("processed_features_sha256") != manifest["processed_features_sha256"]: raise ValueError("Mac report/features identity mismatch")
    mac_valid = mac_report.get("status") == "PASS"
    result = {"status":"PASS","target":manifest["target"],"length":manifest["length"],"gpu":gpu,"reference_commit":UPSTREAM_COMMIT,"reference_reused":reused,"reference_directory":str(ref),"processed_features_sha256":manifest["processed_features_sha256"],"mac_source_commit":manifest["mac_source_commit"],"mac_backend":manifest["mac_backend"],"mac_status":mac_report.get("status","UNAVAILABLE"),"mac_cold_s":mac_report.get("cold_prediction_and_compile_s") if mac_valid else None,"mac_warm_s":mac_report.get("warm_prediction_s") if mac_valid else None,"cuda_cold_s":receipt["cold_prediction_s"],"cuda_warm_s":receipt["warm_prediction_s"],"cuda_warm_samples_s":receipt["warm_samples_s"],"tmtools_version":tm_version,"comparisons":{}}
    if result["mac_warm_s"]: result["mac_over_cuda_warm_ratio"] = result["mac_warm_s"]/result["cuda_warm_s"]
    for phase in ("cold","warm"):
        name=f"prediction_{phase}.npz"
        if name in manifest["files"]:
            result["comparisons"][phase]=compare_predictions(load_npz(checked_file(bundle,manifest,name)),load_npz(ref/name))
    if not result["comparisons"]: result["structure_comparison_status"]="NO_MAC_PREDICTION"
    elif not mac_valid: result["structure_comparison_status"]="MAC_ROUTE_NOT_VERIFIED"
    else: result["structure_comparison_status"]="COMPUTED"
    out.mkdir(parents=True,exist_ok=True); save_json(out/"comparison.json",result); print(json.dumps(result,indent=2),flush=True)
    return result


def compare_cuda_references(a100, t4):
    """Compare two verified stock references from the same exact input and model."""
    a100,t4=Path(a100),Path(t4); ra,rt=read_json(a100/"reference.json"),read_json(t4/"reference.json")
    for directory, receipt, gpu in ((a100,ra,"A100"),(t4,rt,"T4")):
        if receipt["status"]!="PASS" or gpu not in receipt["identity"]["gpu"].upper(): raise ValueError(f"Not a verified {gpu} reference")
        for name, sha in receipt["files"].items():
            if digest(directory/name)!=sha: raise ValueError(f"Changed reference file: {name}")
    keys=("reference_commit","processed_features_sha256","model_config_sha256","weights_sha256","seed","warm_runs")
    if any(ra["identity"][key]!=rt["identity"][key] for key in keys): raise ValueError("A100/T4 input, model or timing protocol differs")
    result={"status":"PASS","target":ra["target"],"length":ra["length"],"a100_gpu":ra["identity"]["gpu"],"t4_gpu":rt["identity"]["gpu"],"a100_cold_s":ra["cold_prediction_s"],"t4_cold_s":rt["cold_prediction_s"],"a100_warm_s":ra["warm_prediction_s"],"t4_warm_s":rt["warm_prediction_s"],"t4_over_a100_warm_ratio":rt["warm_prediction_s"]/ra["warm_prediction_s"],"environment_identical":all(ra["identity"][key]==rt["identity"][key] for key in ("jax","jaxlib","numpy","haiku","tensorflow","python","jax_matmul_precision","xla_flags")),"comparisons":{}}
    for phase in ("cold","warm"):
        name=f"prediction_{phase}.npz"; result["comparisons"][phase]=compare_predictions(load_npz(t4/name),load_npz(a100/name))
    return result


def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("bundle","upstream","assets","cache","out"): p.add_argument("--"+name,required=True,type=Path)
    p.add_argument("--warm-runs",type=int,default=1)
    a=p.parse_args(); run_cuda(a.bundle,a.upstream,a.assets,a.cache,a.out,a.warm_runs)


if __name__ == "__main__": main()

# 2026-12-02: Verify canonical input arrays even on cache hits; add matched A100/T4 direct reference comparison. No inference is repeated to compare cached references.
