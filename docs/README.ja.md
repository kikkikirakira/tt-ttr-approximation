# 近似 TT-TTR 法

離散確率変数に対する非線形演算の出力分布を，Tensor Train（TT）形式と TT-DMRG-cross により近似する研究実装．

## 背景・目的

入力確率変数が d 個，各 support point が n 個の場合，出力値および確率質量を直接保存すると n^d 通りの組合せが必要となる．これに対し，Kirsten らの従来の TT-TTR 法では，support tensor と mass tensor を TT 形式で保持し，加算・減算・乗算を圧縮表現のまま厳密に扱う．

一方，除算・指数演算・その他の一般的な非線形演算では，従来の演算に特化した構成法でコンパクトな TT 構造を維持することが困難となる．この課題は[先行研究の第7.1節「Limitations of TT-TTR」](https://arxiv.org/html/2508.06303v2)にも記載されている．

本研究では，**従来の TT-TTR 法に TT-DMRG-cross を導入し，一般的な非線形演算に対する近似表現へ拡張する**．非線形関数の support tensor を代表点での関数評価から TT 近似し，独立入力の mass tensor には従来の厳密な rank-1 表現を維持することで，全テンソルの構築を必要としない圧縮表現を得る．

## 従来法との比較

| 比較項目 | 従来の TT-TTR 法 | 今回の近似 TT-TTR 法 |
|---|---|---|
| 対象演算 | 加算・減算・乗算の厳密演算 | 除算・三角関数・最小値などを含む一般的な非線形関数の近似 |
| Support tensor | 演算に基づく厳密な構成 | TT-DMRG-cross による近似構成 |
| TT-rank | 演算構造に応じて決定・更新 | 局所 SVD により上限ランク内で適応的に決定 |
| Mass tensor（独立入力） | 厳密な積表現 | 厳密な rank-1 TT 表現を維持 |
| 精度 | 対応演算について離散入力上で厳密（浮動小数点誤差を除く） | 関数・ランク・許容誤差に依存する近似 |

## 本研究の貢献

- **非線形演算への拡張**：従来の厳密な演算別構成に限定されず，任意の多変量関数の support tensor に対する TT 近似を可能とする実装を行った．
- **適応的な低ランク近似**：TT-DMRG-cross，SVD，Maxvol，双方向 sweep および評価点のキャッシュを組み合わせ，全 support tensor を直接構築することなく近似する実装を行った．
- **数値実験による評価**：有限格子の厳密な全列挙およびモンテカルロ法と比較し，出力分布の近似精度，統計量，TT コア保持要素数，計算時間を評価する仕組みを構築した．

本研究は既存の TT-TTR 法と TT-cross 法を組み合わせて非線形演算に対応させるものであり，両者の基礎アルゴリズム自体を新規に提案するものではない．また，一般の非線形関数に対して低ランクや高精度を保証するものではない．本リポジトリに含まれる厳密な疎 TT-TTR 実装は重み付き加算を対象とする．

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
