# Vision Looped MoE Transformer

ローカルの `VisualAtom_dataset` を使う、512×512のRGB画像分類用のVision Transformerです。学習と検証はNVIDIA GPU、画像の推論はCPUで実行します。クラスフォルダ名（例 `00000`）をラベルに使用します。

## セットアップ

Python 3.10以上で、このディレクトリから実行します。学習環境にはCUDA対応版のPyTorchとNVIDIAドライバーが必要です。推論専用環境にはCPU版のPyTorchを使用できます。

```bash
python -m pip install -r requirements.txt
```

## 学習

動作確認用に8クラスから各8枚を抽出し、1エポック学習します。

```bash
python train.py --model-size tiny --epochs 1 --max-classes 8 --max-images-per-class 8 --output checkpoints/smoke.pt
```

約100Mパラメータのモデルを全1,000クラスで30エポック学習するには以下を実行します。デフォルトではクラスごとに約90%を学習、約10%を検証に割り当て、分割は `--seed` で再現できます。現在のデータセットでは学習90万枚、検証10万枚です。

```bash
python train.py --model-size 100m --epochs 30
```

データの既定パスは隣の `VisualAtom_dataset` です。クラスフォルダが直下にある構成と、`image/` の下にある構成の両方を読み込めます。別の場所にあるデータは `--data-root` で指定します。既定の学習デバイスは `cuda:0`、バッチサイズは64、データ読み込みワーカー数は8です。GPUの空きメモリに合わせて `--batch-size` を設定できます。GPUがBF16に対応していると混合精度で学習し、`--fp32` でFP32に切り替えられます。

各エポックの最後に学習・検証の交差エントロピーとtop-1正解率を表示し、モデルとオプティマイザーの状態を `checkpoints/visualatom.pt` に保存します。保存先は `--output` で変更できます。中断した場合は、前回と同じモデル構成・データ分割で `--resume` を使うと最後に完了したエポックの次から再開します。`--epochs` は再開後も合計エポック数です。

```bash
python train.py --epochs 30 --resume checkpoints/visualatom.pt
```

## 推論

```bash
python predict.py ../VisualAtom_dataset/00327/vertex_0222_instance_0809.png --top-k 5
```

各行にクラス名とsoftmax確率が表示されます。別のチェックポイントを使う場合は `--checkpoint` で指定します。

### Hugging Faceから30エポック目のモデルを取得してCPU推論

モデルリポジトリは非公開です。読み取り権限があるHugging Faceアカウントでログインしてください。`hf` が未導入の場合は `python -m pip install -U huggingface_hub` で導入できます。[モデルリポジトリ](https://huggingface.co/alfredplpl/visualatom-looped-moe-100m)

このリポジトリのルートで次を実行すると、30エポック目のチェックポイント（約1.2 GB）を、アップロード時のリビジョンを指定してダウンロードできます。

```bash
hf auth login
hf download alfredplpl/visualatom-looped-moe-100m visualatom.pt \
  --type model \
  --revision 1d5233ad8e2acf9fd8f8fd437da360f557e89741 \
  --local-dir checkpoints/visualatom-100m-30ep
```

セットアップ後、取得したチェックポイントを指定してCPUで分類します。画像パスは手元の画像に置き換えられます。

```bash
python predict.py ../VisualAtom_dataset/00327/vertex_0222_instance_0809.png \
  --checkpoint checkpoints/visualatom-100m-30ep/visualatom.pt \
  --threads 4 --top-k 5
```

## CPU推論の速度計測

30エポック目のチェックポイントを使って、モデルの読み込み時間と1枚あたりの平均推論時間を別々に表示します。

```bash
python benchmark_cpu.py \
  --checkpoint checkpoints/visualatom-100m-30ep.xKufuU/visualatom.pt
```

既定ではCPU 4スレッド、バッチサイズ1で、チェックポイントの設定から再現した検証分割の512×512画像を使います。固定シードで重複なく110枚を抽出し、最初の10枚でウォームアップした後、残り100枚を計測します。画像の読み込みと前処理は計測前に済ませます。

モデルの読み込み時間には、チェックポイントを開いてモデルの重みをCPUメモリに展開する時間を含めます。1枚あたりの推論時間はモデルのフォワードパスのみの平均です。読み込み時間はOSのファイルキャッシュの状態によって変わります。

スレッド数と画像数は `--threads`、`--images`、`--warmup` で変更できます。データセットを移動した場合は `--data-root` に移動先を指定します。

### スレッド数別の計測結果

AMD Ryzen Threadripper 3960Xで、100M構成の30エポック目のチェックポイント `checkpoints/visualatom-100m-30ep.xKufuU/visualatom.pt` を使用しました。各条件を別プロセスで1回ずつ、1、2、4、8、16スレッドの順に実行しました。

各条件で、VisualAtomの検証分割からシード30で選んだ同じ512×512画像100枚を、バッチサイズ1で計測しました。ウォームアップには別の10枚を使いました。平均推論時間はフォワードパスのみで、モデルの読み込み時間には重みのCPUメモリへの展開を含みます。

| CPUスレッド数 | モデル読み込み時間（秒） | 1枚あたりの平均推論時間（ms） |
| ---: | ---: | ---: |
| 1 | 1.082 | 103.01 |
| 2 | 0.910 | 78.12 |
| 4 | 0.876 | 50.47 |
| 8 | 0.795 | 43.77 |
| 16 | 0.932 | 42.69 |

## モデル構成

- 512×512の入力を2段の畳み込みで32×32相当のパッチ256個に変換し、分類トークンを1個加えます。
- 1つのTransformerブロックを既定で3回適用します。Attention、MoE、正規化の重みは各ループで共有します。`--loops` を変えるとブロックの計算回数が変わり、パラメータ数は同じです。
- MoEでは各トークンを1つのexpertにルーティングし、そのexpertだけを計算します。学習時にはルーティングの偏りを抑える補助損失を重み0.01で加えます。

| 構成 | パラメータ数（1,000クラス） | 埋め込み幅 | Attentionヘッド数 | expert数 |
| --- | ---: | ---: | ---: | ---: |
| `100m` | 99,642,424 | 256 | 8 | 64 |
| `tiny` | 358,364 | 96 | 4 | 4 |
