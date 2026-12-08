import atexit
import multiprocessing
import os
import sys

# 以 `python train/preprocess.py` 方式启动时 sys.path[0] 是脚本目录，既不在项目根目录，
# 其下的 train.py 还会遮蔽 train 包；因此移除脚本目录并把项目根目录放到最前面。
_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path[:] = [path for path in sys.path if os.path.abspath(path) != _HERE]
sys.path.insert(0, os.path.dirname(_HERE))

from scipy import signal

inp_root = sys.argv[1]
sr = int(sys.argv[2])
n_p = int(sys.argv[3])
exp_dir = sys.argv[4]
noparallel = sys.argv[5] == "True"
per = float(sys.argv[6])
manifest_path = sys.argv[7] if len(sys.argv) > 7 else ""
import traceback

import librosa
import numpy as np
from scipy.io import wavfile

os.environ["RVC_AUDIO_FORCE_CPU"] = "1"
from infer.audio import load_audio
from train.dataset.slicer2 import Slicer
from i18n.i18n import I18nAuto
from tools.progress import should_report
from tools.multispeaker import ManifestError, load_manifest

i18n = I18nAuto()

f = open("%s/preprocess.log" % exp_dir, "a", encoding="utf8")
atexit.register(lambda: f.close() if not f.closed else None)


def println(strr):
    print(strr)
    f.write("%s\n" % strr)
    f.flush()


class PreProcess:
    def __init__(self, sr, exp_dir, per=3.7):
        self.slicer = Slicer(
            sr=sr,
            threshold=-42,
            min_length=1500,
            min_interval=400,
            hop_size=15,
            max_sil_kept=500,
        )
        self.sr = sr
        self.bh, self.ah = signal.butter(N=5, Wn=48, btype="high", fs=self.sr)
        self.per = per
        self.overlap = 0.3
        self.tail = self.per + self.overlap
        self.max = 0.9
        self.alpha = 0.75
        # 唱歌干声底噪下限保护：避免把句尾纯静音/微弱房间底噪（<-34 dBFS 峰值或 <-46 dBFS RMS）经峰值归一化放大 +35dB 污染训练集
        self.min_peak = 0.02
        self.min_rms = 0.005
        self.exp_dir = exp_dir
        self.gt_wavs_dir = "%s/0_gt_wavs" % exp_dir
        self.wavs16k_dir = "%s/1_16k_wavs" % exp_dir
        os.makedirs(self.exp_dir, exist_ok=True)
        os.makedirs(self.gt_wavs_dir, exist_ok=True)
        os.makedirs(self.wavs16k_dir, exist_ok=True)

    def norm_write(self, tmp_audio, output_key, idx1):
        if tmp_audio is None or len(tmp_audio) == 0:
            return False
        tmp_max = float(np.abs(tmp_audio).max())
        tmp_rms = float(np.sqrt(np.mean(np.square(tmp_audio, dtype=np.float64))))
        if not np.isfinite(tmp_max) or tmp_max <= 0 or tmp_max > 2.5:
            println(
                i18n("[数据切分][跳过] 无效或异常音频片段：%s_%s | 峰值：%s")
                % (output_key, idx1, tmp_max)
            )
            return False
        if tmp_max < self.min_peak or tmp_rms < self.min_rms:
            println(
                "[数据切分][跳过] 纯静音或过弱底噪片段（防止归一化放大底噪）：%s_%s | peak=%.4f | rms=%.5f"
                % (output_key, idx1, tmp_max, tmp_rms)
            )
            return False
        tmp_audio = (tmp_audio / tmp_max * (self.max * self.alpha)) + (
            1 - self.alpha
        ) * tmp_audio
        wavfile.write(
            "%s/%s_%s.wav" % (self.gt_wavs_dir, output_key, idx1),
            self.sr,
            tmp_audio.astype(np.float32),
        )
        audio_16k = librosa.resample(
            tmp_audio, orig_sr=self.sr, target_sr=16000
        ).astype(np.float32)
        wavfile.write(
            "%s/%s_%s.wav" % (self.wavs16k_dir, output_key, idx1),
            16000,
            audio_16k,
        )
        return True

    def pipeline(self, path, output_key, progress_index, total):
        try:
            audio = load_audio(path, self.sr)
            # zero phased digital filter cause pre-ringing noise...
            # audio = signal.filtfilt(self.bh, self.ah, audio)
            audio = signal.lfilter(self.bh, self.ah, audio)

            idx1 = 0
            # DistributedBucketSampler 最小桶界约 0.75s 且 slicer 句尾保留 0.5s 静音，
            # 要求残余尾段 >= 1.0s，既完整保留正常乐句与句尾长音，又杜绝超短纯静音尾段浪费特征提取或放大底噪
            min_tail_samples = int(self.sr * 1.0)
            for seg in self.slicer.slice(audio):
                if len(seg) < min_tail_samples:
                    continue
                i = 0
                tmp_audio = None
                while 1:
                    start = int(self.sr * (self.per - self.overlap) * i)
                    i += 1
                    if len(seg[start:]) > self.tail * self.sr:
                        tmp_audio = seg[start : start + int(self.per * self.sr)]
                        if self.norm_write(tmp_audio, output_key, idx1):
                            idx1 += 1
                    else:
                        tmp_audio = seg[start:]
                        break
                # 保留每个乐句的短句本体与句尾长音/气声，避免静默丢弃有效人声导致过拟合机械音
                if tmp_audio is not None and len(tmp_audio) >= min_tail_samples:
                    if self.norm_write(tmp_audio, output_key, idx1):
                        idx1 += 1
            if should_report(progress_index, total):
                println(
                    i18n("[数据切分] 进度：%s/%s | %s")
                    % (progress_index + 1, total, os.path.basename(path))
                )
            return True
        except Exception:
            println(
                i18n("[数据切分][失败] %s\n%s")
                % (path, traceback.format_exc())
            )
            return False

    def pipeline_mp(self, infos):
        success = 0
        failed = 0
        for path, output_key, progress_index, total in infos:
            if self.pipeline(path, output_key, progress_index, total):
                success += 1
            else:
                failed += 1
        if infos:
            println(
                i18n("[数据切分] 子任务完成 | 成功：%s | 失败：%s")
                % (success, failed)
            )

    def pipeline_mp_inp_dir(self, inp_root, n_p):
        try:
            names = sorted(
                name for name in os.listdir(inp_root)
                if os.path.isfile(os.path.join(inp_root, name))
            )
            total = len(names)
            infos = [
                ("%s/%s" % (inp_root, name), str(idx), idx, total)
                for idx, name in enumerate(names)
            ]
            worker_count = max(n_p, 1)
            worker_count = min(worker_count, max(total, 1))
            println(
                i18n("[数据切分] 待处理：%s | 进程数：%s")
                % (total, worker_count)
            )
            if noparallel:
                for i in range(worker_count):
                    self.pipeline_mp(infos[i::worker_count])
            else:
                ps = []
                for i in range(worker_count):
                    p = multiprocessing.Process(
                        target=self.pipeline_mp, args=(infos[i::worker_count],)
                    )
                    ps.append(p)
                    p.start()
                for i in range(worker_count):
                    ps[i].join()
        except Exception:
            println(i18n("[数据切分][失败] %s") % traceback.format_exc())

    def pipeline_mp_manifest(self, manifest_entries, n_p):
        infos = [
            (entry["path"], entry["output_key"], idx, len(manifest_entries))
            for idx, entry in enumerate(manifest_entries)
        ]
        total = len(infos)
        worker_count = max(n_p, 1)
        worker_count = min(worker_count, max(total, 1))
        println(
            i18n("[数据切分] 多说话人待处理：%s | 进程数：%s")
            % (total, worker_count)
        )
        if noparallel:
            for i in range(worker_count):
                self.pipeline_mp(infos[i::worker_count])
            return
        ps = []
        for i in range(worker_count):
            p = multiprocessing.Process(
                target=self.pipeline_mp, args=(infos[i::worker_count],)
            )
            ps.append(p)
            p.start()
        for p in ps:
            p.join()


def preprocess_trainset(inp_root, sr, n_p, exp_dir, per):
    pp = PreProcess(sr, exp_dir, per)
    println(i18n("[数据切分] 开始"))
    if manifest_path:
        try:
            manifest = load_manifest(exp_dir)
            for output_dir in (pp.gt_wavs_dir, pp.wavs16k_dir):
                for name in os.listdir(output_dir):
                    if name.startswith("ms") and name.endswith(".wav"):
                        try:
                            os.remove(os.path.join(output_dir, name))
                        except OSError:
                            pass
            pp.pipeline_mp_manifest(manifest["entries"], n_p)
        except ManifestError as error:
            println(i18n(error.key) % error.values)
            raise
    else:
        for output_dir in (pp.gt_wavs_dir, pp.wavs16k_dir):
            for name in os.listdir(output_dir):
                if name.startswith("ms") and name.endswith(".wav"):
                    try:
                        os.remove(os.path.join(output_dir, name))
                    except OSError:
                        pass
        pp.pipeline_mp_inp_dir(inp_root, n_p)
    println(i18n("[数据切分] 完成"))


if __name__ == "__main__":
    preprocess_trainset(inp_root, sr, n_p, exp_dir, per)
