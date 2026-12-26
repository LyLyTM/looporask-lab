# looporask-lab

Mô hình hữu hạn **chính xác** (số hữu tỉ `Fraction`, thư viện chuẩn thuần)
của câu hỏi: decision model nên tiêu thêm compute ở đâu — **loop** thêm
lớp, **ask** (phân rã: model chỉ tra từng fact, code kết hợp), hay
**reasoning bằng token** — tự hình thức hoá từ abstract của bài
[Loop or Ask? Where Decision Models Should Spend Extra Compute](https://arxiv.org/abs/2612.40766)
(Peize Ding, arXiv:2612.40766, nộp 22/12/2026).

> Chỉ đọc abstract. Các model looped thật, ALFWorld và mọi số liệu của
> bài báo **không** được tái lập ở đây. Mọi con số dưới đây là của mô
> hình nhỏ tự định nghĩa trong repo.

## Mô hình

Một quyết định gồm **đọc fact** + **kết hợp fact**. Ba cách tiêu compute:

- **Loop**: mỗi vòng thêm giảm một nửa lỗi đọc từng fact
  (`1/4 → 1/8 → … → 1/256`), nhưng số fact kết hợp được bão hoà ở 4.
- **Ask**: model chỉ tra một fact mỗi lần (lỗi tra tập trung `1/16`),
  code kết hợp chính xác; kiểm tra theo thứ tự ưu tiên và dừng sớm.
- **Token**: trượt mỗi bước `1/32`, không trần kết hợp, nhưng ngân sách
  token cắt ngắn thủ tục dài và độ trễ cao (16 token/bước).

Ba họ quyết định như abstract: **rule ưu tiên** (rule đúng đầu tiên
thắng, DP 3 trạng thái exact), **chuỗi liên kết** (đi theo n link),
**FrozenLake trơn** (trượt: hướng định 1/2, mỗi hướng vuông góc 1/4;
DP chân trời hữu hạn exact, ask đọc bản đồ rồi lập kế hoạch bằng DP,
loop là lookahead xác định bỏ qua độ trượt).

## Phát hiện chính (mô hình tự định nghĩa)

- **Loop chữa đọc, không chữa kết hợp — và bão hoà có vách**: fact đơn
  0,7500 → 0,9961 sau 6 loop, nhưng với 12 rule, lãi biên mỗi loop
  0,2119 → 0,1685 → 0,1237 rồi **sụp xuống 0,0248** đúng lúc capacity
  chạm trần 4 (n=2 thì lãi giảm trơn một nửa mỗi vòng). Trần kết hợp
  đặt trần độ chính xác loop ở ~0,80 dù đọc gần như hoàn hảo.
- **Ask thắng loop từ n=9 rule** (0,8339 so loop tốt nhất 0,8086 tại
  n=12) và tiệm cận đúng `5/6` khi n→∞; token cao nhất (0,9122, tiệm
  cận `31/34`) nhưng đắt gấp ~68 lần ask theo đơn vị chi phí
  (192 token so 2,81 lượt tra kỳ vọng — ask dừng sớm nên chỉ tra
  trung bình 2,81/12 fact, acc/cost 0,2969 cao nhất bảng).
- **Chuỗi liên kết có vách capacity tuyệt đối**: chuỗi dài hơn capacity
  (n≥5) thì loop đúng **chính xác 1/4** — mức đoán đều — bất kể đọc tốt
  đến đâu, vì link ngoài capacity không được đi theo. Ask suy giảm trơn
  (0,5957 tại n=12), token tốt nhất (0,7624) nhưng ngân sách 8 bước
  cắt chuỗi 12 link cũng rơi thẳng về 1/4.
- **Câu hỏi con tự kết hợp giết ask**: chunk=1 (tra từng fact) 0,8339,
  chunk=2 đã sụp còn 0,3759, chunk=8 còn 0,2617 (n=12) — phân rã chỉ
  có giá trị khi câu hỏi con thật sự là một lần tra.
- **Mô tả thủ tục cho model chỉ đóng một phần khoảng cách**: loop2
  0,6362, cộng capacity +2 (được mô tả quy trình) 0,7594, vẫn dưới ask
  0,8339 nơi code kết hợp thay model.
- **Mật độ rule đổi người thắng**: p=1/10 và 1/3 ask thắng loop6
  (0,6521/0,8339 so 0,6188/0,8038), nhưng p≥1/2 loop thắng
  (0,9314/0,9936 so 0,8824/0,9231) vì rule đúng đầu tiên hiếm khi nằm
  ngoài capacity. Ask đáng nhất khi đáp án nằm sâu.
- **FrozenLake: lookahead sâu hơn không tốt hơn**: 3×3 mọi độ sâu
  lookahead xác định đều 0,3747 (H=12) so tối ưu 0,5181 và ask 0,4640;
  4×4 đỉnh ở độ sâu 3–4 (0,1183, gần tối ưu 0,1247) rồi **tụt về mức
  greedy 0,0516** ở độ sâu ≥6 — tự tin vào mô hình xác định sai.
  (Không chân trời thì tối ưu = 1 chắc chắn bằng cách ôm tường, nên
  phải đo theo chân trời hữu hạn.)
- **Tra lặp có bỏ phiếu cứu ask, nhưng tương quan đặt sàn**: 5 phiếu
  (rho=1/4) hạ lỗi tra 0,0625 → 0,0173, ask n=12 lên 0,9502 vượt cả
  token 0,9122; nhưng sàn lỗi `rho·e = 1/64` không phiếu nào phá được,
  rho=1 thì bỏ phiếu vô ích exact.

## Chạy

```bash
python3 -m unittest discover -s tests   # 28 test
python3 benchmarks/run_benchmarks.py    # 10 bảng, ~7 giây
```

## English summary

Exact rational model of loop vs ask (decompose-and-lookup) vs token
reasoning for decision models, formalised from the abstract of
arXiv:2612.40766 only. Loops halve per-fact read error but combining
capacity saturates, creating a marginal-gain cliff and an exact
guess-floor on chains longer than capacity; ask wins from 9 priority
rules at a fraction of token cost thanks to early stopping, but
sub-questions that themselves combine destroy it; deterministic
lookahead planning on slippery FrozenLake saturates then declines with
depth while ask (read map + exact DP) stays near optimal; voted lookups
beat tokens until correlated error floors them.

MIT License. Tác giả: Ly Ly.
