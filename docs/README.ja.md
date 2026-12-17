# 近似 TT-TTR 法

離散確率変数に対する非線形演算の出力分布を，Tensor Train（TT）形式と TT-DMRG-cross により近似する研究実装．

## 背景・目的

入力確率変数が d 個，各 support point が n 個の場合，出力値および確率質量を直接保存すると n^d 通りの組合せが必要となる．TT-TTR の support tensor と mass tensor を TT 形式で扱う考え方を利用し，非線形関数の support tensor を cross 近似することで，全テンソルを構築せずに圧縮表現を得ることを目的とする．

## 手法

1. 各入力の support と probability mass を設定する．
2. 独立入力の joint mass tensor を rank-1 TT で表現する．
3. support tensor の隣接する2コアに対応する局所ブロックを評価する．
4. SVD によりランクを選択し，Maxvol により代表indexを選択する．
5. 左から右，右から左への sweep を繰り返し，TTコアを更新する．
6. 近似 support tensor の値をヒストグラムのbinに割り当て，mass tensor で重み付けする．厳密な有限格子全列挙，およびモンテカルロ法と比較する．

平均は support TT と mass TT の内積で全列挙せず計算できる．ヒストグラムの算出については，元の実装と同様に全index走査が必要であり，次元の呪いを完全に解消するものではない．

## 実行

```bash
python -m pip install -r requirements.txt
python -m ttttr --kind sinc_sum --d 6 --n 7 --samples 10000
python -m ttttr --kind pairwise --d 4 --n 7
python -m ttttr --kind arrival_time --d 4 --n 7
python -m unittest discover -s tests -v
```

実験結果は `outputs/` に PNG・CSV・JSON として保存される．`--max-states` により全列挙の上限を設定する．元のインターン実験で用いた d=8，n=9 の場合は 43,046,721 状態となるため，実行時間とメモリに注意が必要．

## 評価例

sinc_sum（d=6，n=7）の再現実験では，support・mass の TTコア保持要素数は 1,820，dense tensor の保持要素数は 235,298 となった（約129倍の圧縮）．ヒストグラム L1 誤差は TT-TTR で約 4.80×10^-13，MC 10,000回で約 2.87×10^-2．ただし，この例では直接全列挙や MC のほうが高速であった．保持要素数の比は，cache や一時配列も含めたピークメモリの比ではない．

![再現実験結果](../examples/sinc_sum_d6_n7.png)

## 今後の課題

- 非滑らかな関数や局所的なピークへの対応
- 近似誤差の評価とTT-rank・sweep回数の選択
- 全列挙に依存しない分布集計
- より高次元の問題への拡張

## 出典

[英語README](../README.md) の References を参照．本実装は先行研究の TT-TTR と TT-cross の考え方を組み合わせ，非線形演算の近似・検証を行うものである．
