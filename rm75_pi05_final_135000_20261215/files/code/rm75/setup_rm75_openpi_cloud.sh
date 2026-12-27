#!/usr/bin/env bash
# Run on the new RM75 AutoDL instance, never the previous LIBERO instance.
set -Ee -o pipefail
umask 022
project_root=/root/autodl-tmp/pi_real
openpi_rev=215abfb217dbac7d5f1273282331b9b1866c0479
mkdir -p "$project_root"/{data,models,outputs,.cache,tmp}
run_dir=$(mktemp -d "$project_root/outputs/env_install_XXXXXXXX")
exec > >(tee -a "$run_dir/install.log") 2>&1
trap 'result=$?; printf "%s\n" "$result" > "$run_dir/exit_code"; exit "$result"' EXIT
printf 'Installation record: %s\n' "$run_dir"
source /root/miniconda3/etc/profile.d/conda.sh
mkdir -p /root/autodl-tmp/conda/{envs,pkgs}
conda config --add pkgs_dirs /root/autodl-tmp/conda/pkgs
conda config --add envs_dirs /root/autodl-tmp/conda/envs
if [ ! -x /root/autodl-tmp/conda/envs/pi_real/bin/python ]; then
    conda create --override-channels \
        -c https://mirrors.tuna.tsinghua.edu.cn/anaconda/pkgs/main \
        --repodata-fn current_repodata.json \
        --prefix /root/autodl-tmp/conda/envs/pi_real python=3.11 pip -y
fi
/root/autodl-tmp/conda/envs/pi_real/bin/python -c 'import sys; assert sys.version_info[:2] == (3, 11), sys.version'
if [ -f "$project_root/env_pi.sh" ]; then
    cp -p "$project_root/env_pi.sh" "$run_dir/env_pi.before.sh"
fi
cat > "$project_root/env_pi.sh" <<'EOF'
source /root/miniconda3/etc/profile.d/conda.sh
conda activate /root/autodl-tmp/conda/envs/pi_real
export XDG_CACHE_HOME=/root/autodl-tmp/pi_real/.cache
export PIP_CACHE_DIR=/root/autodl-tmp/pi_real/.cache/pip
export UV_CACHE_DIR=/root/autodl-tmp/pi_real/.cache/uv
export HF_HOME=/root/autodl-tmp/pi_real/.cache/huggingface
export OPENPI_DATA_HOME=/root/autodl-tmp/pi_real/.cache/openpi
export TMPDIR=/root/autodl-tmp/pi_real/tmp
export UV_LINK_MODE=copy
export GIT_LFS_SKIP_SMUDGE=1
export JAX_PLATFORMS=cpu
EOF
source "$project_root/env_pi.sh"
mkdir -p /root/.config/uv
if [ ! -f /root/.config/uv/uv.toml ]; then
    printf 'concurrent-downloads = 4\nconcurrent-installs = 2\nconcurrent-builds = 1\n' > /root/.config/uv/uv.toml
fi
cp /root/.config/uv/uv.toml "$run_dir/uv-user-config.toml"
export DEBIAN_FRONTEND=noninteractive
apt-get update
apt-get install -y git git-lfs build-essential pkg-config ffmpeg libgl1 libglib2.0-0
git lfs install
python -m pip install --index-url https://pypi.tuna.tsinghua.edu.cn/simple --upgrade pip uv
if [ -f /etc/network_turbo ]; then
    # Scope the AutoDL proxy to GitHub; leave package mirror traffic direct.
    (
        source /etc/network_turbo >/dev/null 2>&1
        if [ -n "${https_proxy:-}" ]; then
            git config --global 'http.https://github.com/.proxy' "$https_proxy"
        fi
    )
fi
cd "$project_root"
if [ ! -d openpi ]; then
    git clone --depth 1 https://github.com/Physical-Intelligence/openpi.git openpi
fi
cd openpi
test "$(git remote get-url origin)" = https://github.com/Physical-Intelligence/openpi.git
if [ "$(git rev-parse HEAD)" != "$openpi_rev" ]; then
    test -z "$(git status --porcelain)"
    git fetch --depth 1 origin "$openpi_rev"
    git checkout --detach "$openpi_rev"
fi
git submodule update --init --recursive --depth 1
git rev-parse HEAD > "$run_dir/openpi_commit.txt"
git submodule status --recursive > "$run_dir/submodules.txt"
uv --version > "$run_dir/uv_version.txt"
uv export --frozen --no-dev --no-hashes --output-file "$run_dir/requirements-conda.txt"
install_requirements="$run_dir/requirements-conda.txt"
if [ -f "$project_root/.cache/verified-wheels/manifest.json" ]; then
    python - "$run_dir" <<'PY'
import hashlib
import json
from pathlib import Path
import sys
run = Path(sys.argv[1])
manifest = Path('/root/autodl-tmp/pi_real/.cache/verified-wheels/manifest.json')
items = json.loads(manifest.read_text())
requirements = (run / 'requirements-conda.txt').read_text()
for item in items:
    wheel = Path(item['path'])
    with wheel.open('rb') as stream:
        assert hashlib.file_digest(stream, 'sha256').hexdigest() == item['sha256'], wheel
    prefix = f"{item['name']}=={item['version']}"
    lines = []
    replaced = 0
    for line in requirements.splitlines(keepends=True):
        if line.startswith(prefix) and line[len(prefix):len(prefix)+1] in (' ', '\n', ''):
            line = f"{item['name']} @ {wheel.as_uri()}" + line[len(prefix):]
            replaced += 1
        lines.append(line)
    assert replaced == 1, (item['name'], replaced)
    requirements = ''.join(lines)
(run / 'requirements-install.txt').write_text(requirements)
(run / 'verified-wheels.json').write_text(manifest.read_text())
PY
    install_requirements="$run_dir/requirements-install.txt"
fi
uv pip install --python "$CONDA_PREFIX/bin/python" --link-mode copy \
    --index-url https://pypi.tuna.tsinghua.edu.cn/simple -r "$install_requirements"
python - <<'PY'
from pathlib import Path
import shutil
import transformers
assert transformers.__version__ == '4.53.2', transformers.__version__
src = Path('src/openpi/models_pytorch/transformers_replace')
assert src.is_dir()
dst = Path(transformers.__file__).parent
shutil.copytree(src, dst, dirs_exist_ok=True)
print('Applied official Transformers patches:', dst)
PY
python -m pip check
python -m pip freeze > "$run_dir/pip-freeze.txt"
conda env export > "$run_dir/conda-environment.yml"
python scripts/train_pytorch.py --help > "$run_dir/train_pytorch_help.txt"
python scripts/compute_norm_stats.py --help > "$run_dir/compute_norm_stats_help.txt"
python scripts/serve_policy.py --help > "$run_dir/serve_policy_help.txt"
printf 'Dependency installation complete. GPU and video validation are separate.\n'
