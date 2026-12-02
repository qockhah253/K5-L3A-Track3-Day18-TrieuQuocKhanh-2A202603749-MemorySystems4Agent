# Báo cáo cá nhân — Day18 Track3: Memory Systems for AI Agent

## Thông tin và cách tái hiện

- **Họ và tên:** Triệu Quốc Khánh
- **MSSV:** `2A202603749`
- **Link repo và commit code đã chạy:** `https://github.com/qockhah253/K5-L3A-Track3-Day18-TrieuQuocKhanh-2A202603749-MemorySystems4Agent` — commit code & log đã kiểm chứng: `cd324f1` (nhánh `main`)
- **Môi trường thực tế:**
  - Hệ điều hành: Windows 10/11 (`win32`, PowerShell 5.1)
  - Python: `Python 3.11.9`
  - Thư viện cài đặt (`lab/config/requirements.txt`): `python-dotenv==1.0.1`, `tabulate==0.9.0`, `pytest==8.4.2`
- **Lệnh cài đặt và tái hiện đầy đủ từ thư mục gốc repo:**

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install -r lab/config/requirements.txt

# Kiểm tra tính toàn vẹn file khóa và hạ tầng
python lab/tools/check_frozen.py
python lab/tools/test_lab.py --smoke -q

# Chạy bộ test cố định, test cá nhân và benchmark (lưu log UTF-8)
python lab/tools/test_lab.py lab/tests/autograder -q
python lab/tools/test_lab.py lab/tests/student -q
python lab/src/benchmark.py
```

---

## Thiết kế CP1–CP3

### 1. Kiến trúc tách biệt ba lớp bộ nhớ
Hệ thống trong `AdvancedAgent` (`lab/src/agent_advanced.py`) tách bạch rõ ba lớp nhớ theo đúng mục đích sử dụng, đối chứng trực tiếp với `BaselineAgent` (`lab/src/agent_baseline.py`) chỉ có bộ nhớ ngắn hạn theo từng phiên:

1. **Within-session short-term memory (`messages`):**
   - Ở `BaselineAgent`, toàn bộ lịch sử `user`/`assistant` của một `thread_id` được giữ nguyên trong `SessionState.messages` trên RAM; khi mở `thread_id` mới, lịch sử rỗng nên agent không mang bất kỳ thông tin nào sang phiên sau.
   - Ở `AdvancedAgent`, phần lịch sử nguyên văn chỉ giữ tối đa `compact_keep_messages` (mặc định `4` message gần nhất) thông qua `CompactMemoryManager.context()` để duy trì mạch hội thoại tức thời.
2. **Persistent profile memory (`User.md`):**
   - Được quản lý bởi `UserProfileStore` (`lab/src/memory_store.py`), ánh xạ mỗi `user_id` tới một file `state/profiles/<folder>/User.md` riêng trên ổ đĩa.
   - Ở mỗi lượt trả lời, `AdvancedAgent._offline_response()` và `_estimate_prompt_context_tokens()` luôn đọc trực tiếp từ `self.profile_store` thay vì giữ cache trên RAM, đảm bảo khi hủy và tạo lại instance mới (`AdvancedAgent(config, force_offline=True)`) agent vẫn truy xuất đầy đủ thông tin đã học.
3. **Compact memory (`summary`):**
   - Được quản lý bởi `CompactMemoryManager` và `summarize_messages()` (`lab/src/memory_store.py`). Khi tổng token của `summary + messages` trong một thread vượt `threshold_tokens` **và** số lượng tin nhắn lớn hơn `keep_messages`, các tin nhắn cũ (`messages[:-keep_messages]`) được nén vào `summary`, chỉ giữ nguyên văn `messages[-keep_messages:]` và tăng bộ đếm `compactions` thêm `1`.
   - `summarize_messages()` cấu trúc bản tóm tắt thành hai phần: `Thông tin chính:` (kế thừa và cập nhật mọi fact ổn định từ `summary` cũ sang lần nén mới, không bị trôi mất sau hàng chục lần nén liên tiếp) và `Lược sử:` (giữ tối đa `max_items=6` đoạn tóm tắt ngắn `<= 96` ký tự của các lượt nội dung thực chất, loại bỏ các câu xác nhận ngắn của assistant).

### 2. Bộ ước lượng token dùng chung (`estimate_tokens`)
Hàm `estimate_tokens(text)` (ký hiệu $T(s)$ với $s = \mathrm{strip}(\text{text})$) trong `lab/src/memory_store.py` loại bỏ khoảng trắng đầu/cuối, trả về `0` nếu chuỗi rỗng, và tính số nguyên dương theo quy tắc xấp xỉ 4 ký tự / token:

$$
T(s) = \max\!\left(1,\; \left\lfloor \frac{|s| + 3}{4} \right\rfloor\right) \quad \text{khi } |s| > 0, \qquad T(\emptyset) = 0
$$

Cùng một hàm `estimate_tokens` này được dùng thống nhất cho bộ đếm của `BaselineAgent`, `AdvancedAgent`, điều kiện kích hoạt `CompactMemoryManager` và hàm chấm `heuristic_quality`.

### 3. Định dạng hồ sơ `User.md`, xử lý đính chính (correction) và lọc nhiễu
- **Định dạng hồ sơ:** Mỗi trường ổn định trong `PROFILE_FIELDS` (`name`, `location`, `profession`, `response_style`, `interests`, `favorite_drink`, `favorite_food`, `pet`) được ghi thành từng dòng Markdown tường minh dạng `- **location** (Nơi ở hiện tại): Huế`. Khi một trường đơn trị thay đổi giá trị, `UserProfileStore.upsert_facts()` gọi `edit_text()` để thay thế đúng dòng cũ tại chỗ; đồng thời bảo toàn các dòng ghi chú tùy chỉnh nếu có.
- **Xử lý correction và lọc nhiễu (`extract_profile_updates`):**
  1. Chuẩn hóa Unicode `NFC` và tách câu bằng `vi_text.split_sentences()`.
  2. **Loại bỏ câu hỏi:** Bỏ qua mọi câu kết thúc bằng `?`, câu nghi vấn gián tiếp cuối câu (`phải không`, `đúng không`, `là gì`, `ở đâu`, `nghề gì`, `con gì`, `thế nào`) và câu yêu cầu nhắc lại (`bạn có biết`, `nhắc lại giúp`, `tóm tắt ngắn về mình`). Nhờ đó câu hỏi chứa địa danh cũ như *"Mình có sống ở Đà Nẵng không?"* không bao giờ ghi đè hồ sơ.
  3. **Loại bỏ câu đùa và chuyến đi tạm thời:** Các câu khẳng định đùa hồi tố (*"..., nhưng đó chỉ là câu đùa"*) hoặc mệnh đề chứa dấu hiệu đùa (`câu đùa`, `nói đùa`, `hay là chuyển sang...`), mệnh đề chỉ chuyến đi ngắn ngày (`chỉ là nơi`, `đi họp`, `bay ra họp`, `công tác`, `du lịch`, `vài ngày`) và câu rào đón giả định về thông tin cũ (`Nếu ... đừng lấy / thông tin cũ / ví dụ cũ`) đều bị chặn trước khi trích xuất.
  4. **Tách mệnh đề tương phản cho đính chính:** Mỗi câu được tách theo các liên từ đối lập (`,`, `;`, `nhưng`, `chứ`, `mà`, `dù`, `vì`). Mệnh đề mang từ khóa phủ định hoặc thu hồi quá khứ (`không còn`, `không sống`, `không ở`, `không phải`, `lúc đầu`, `trước đây`, `trước đó`, `thông tin cũ`) bị bỏ qua; chỉ mệnh đề khẳng định hiện tại được trích xuất và **ghi đè hoàn toàn** giá trị cũ trong `User.md` (bất kể mệnh đề cũ đứng trước hay đứng sau). Khi trả lời recall qua `build_recall_answer()`, agent chỉ đọc giá trị hiện hành của các trường được hỏi nên tuyệt đối không liệt kê lẫn lộn cả fact cũ lẫn fact mới.

### 4. Cô lập người dùng, cô lập thread và bảo vệ đường dẫn
- **Bảo vệ đường dẫn (`UserProfileStore.path_for`):** Từ chối ngay bằng `ValueError` với mọi `user_id` rỗng hoặc chứa `..`, `/`, `\`, `:`, `\x00`. Với `user_id` chữ thường an toàn (`[a-z0-9_-]+`), đường dẫn giữ nguyên tên thư mục dễ đọc; với `user_id` có chữ hoa hoặc ký tự đặc biệt, tên thư mục được gắn thêm mã băm `SHA-256` 10 ký tự để tránh xung đột trên hệ thống tập tin không phân biệt hoa-thường của Windows, sau đó kiểm tra khóa cuối bằng `candidate.resolve().is_relative_to(root_dir.resolve())`.
- **Tách biệt thread giữa nhiều người dùng:** Trong `AdvancedAgent`, khóa lưu trong `CompactMemoryManager` được đóng gói thành `f"{user_id}::{thread_id}"` (`_scoped_thread_id`). Nhờ vậy hai người dùng khác nhau dù truyền cùng một tên `thread_id` vẫn có lịch sử và `summary` tách biệt hoàn toàn.

---

## Hai bảng benchmark CP4

Kết quả dưới đây trích xuất trực tiếp từ file log chạy thật [`lab/results/benchmark.txt`](../../lab/results/benchmark.txt):

### 1. Bảng kết quả thực nghiệm

#### Standard Benchmark (10 conversations, 101 turns, 14 recall questions)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2704 |                     12239 |                   0.00 |               1.00 |                       0 |             0 |
| Advanced |                2857 |                     26709 |                   1.00 |               5.00 |                     673 |             0 |

#### Long-Context Stress Benchmark (1 conversations, 16 turns, 3 recall questions)

| Agent    |   Agent tokens only |   Prompt tokens processed |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Compactions |
|----------|---------------------|---------------------------|------------------------|--------------------|-------------------------|---------------|
| Baseline |                2726 |                     21815 |                   0.00 |               1.00 |                       0 |             0 |
| Advanced |                2869 |                      9583 |                   1.00 |               5.00 |                     537 |            15 |

### 2. Định nghĩa chỉ số, phạm vi đo và tính lặp lại
- **Cross-session recall (`recall_points`):** Chuẩn hóa cả câu trả lời và từng phần tử trong `expected_contains` bằng `unicodedata.normalize("NFC", text).casefold()`. Nếu `expected` rỗng trả `0.0`; khớp toàn bộ trả `1.0`; khớp một phần trả `0.5`; không khớp trả `0.0`. Điểm bảng là trung bình cộng trên toàn bộ câu recall của suite (`14` câu cho Standard, `3` câu cho Stress).
- **Công thức `Response quality` (`heuristic_quality` trong đoạn `[0, 5]`):**
  Với câu trả lời rỗng trả `0.0`. Ngược lại, điểm tổng là tổng 3 thành phần (giới hạn trong `[0.0, 5.0]`):

  $$
  Q = \min\!\left(5.0,\; Q_{\mathrm{fact}} + Q_{\mathrm{info}} + Q_{\mathrm{form}}\right)
  $$

  Trong đó:
  - $Q_{\mathrm{fact}} \in [0, 3.0]$: bằng $3.0 \times \dfrac{m}{k}$ với $m$ là số chuỗi kỳ vọng xuất hiện trên tổng số $k$ chuỗi của `expected` (hoặc `1.5` nếu `expected` rỗng).
  - $Q_{\mathrm{info}} \in [0, 1.0]$: bằng `0.0` nếu câu trả lời từ chối/không nhớ (*"chưa có thông tin"*, *"không biết"*, *"không nhớ"*); bằng `1.0` nếu độ dài `>= 12` ký tự (ngược lại `0.5`).
  - $Q_{\mathrm{form}} \in [0, 1.0]$: gồm `+0.5` nếu độ dài nằm trong khoảng súc tích `3 <= estimate_tokens(answer) <= 80` (ngược lại `+0.2`) và `+0.5` nếu câu có cấu trúc/dấu câu rõ ràng (`.`, `!`, bullet `- ` hoặc nhãn `: `, ngược lại `+0.2`).
  - *Giới hạn của công thức:* Đây thuần túy là heuristic định lượng độ phủ từ khóa và hình thức câu cho chế độ offline, không đánh giá được tính trôi chảy ngữ nghĩa sâu hay phát hiện mâu thuẫn logic tinh vi như một LLM Judge thực thụ.
- **Phạm vi cộng token và compaction:**
  - Mỗi conversation chạy trên một training thread riêng, ngay sau đó từng câu hỏi trong `recall_questions` được hỏi trên **một fresh thread mới hoàn toàn** (tổng cộng `10 + 14 = 24` threads ở Standard và `1 + 3 = 4` threads ở Stress).
  - `Agent tokens only`: Tổng `estimate_tokens(user) + estimate_tokens(assistant)` tính đúng 1 lần cho mọi lượt ở tất cả training và recall threads.
  - `Prompt tokens processed`: Tổng ngữ cảnh thực tế nạp vào mỗi lượt ở mọi thread (Baseline: toàn bộ lịch sử thread tính đến lượt đó; Advanced: `User.md` + `summary` + `recent messages` đã chứa lượt user hiện tại đúng 1 lần).
  - `Compactions` và `Memory growth (bytes)`: Tổng số lần nén của tất cả training + recall threads và chênh lệch kích thước file `User.md` sau trừ trước của mọi user trong suite.
- **Cô lập state sạch và đối chiếu hai lần chạy:** Mỗi suite khởi tạo `tempfile.TemporaryDirectory` riêng kèm `dataclasses.replace(base_config, state_dir=Path(tmp_dir))`. Chạy `python lab/src/benchmark.py` hai lần liên tiếp cho kết quả trùng khớp tuyệt đối trên cả 6 cột ở cả hai bảng (và được kiểm tra tự động trong `test_benchmark_reproducibility_with_clean_state`).

---

## Phân tích và test CP5

### 1. Phân tích kết quả thực nghiệm và các đánh đổi (trade-offs)
- **Khả năng nhớ xuyên phiên và qua instance mới:** `BaselineAgent` đạt `0.00` recall trên cả hai suite vì mỗi câu hỏi recall nằm ở một thread mới rỗng lịch sử (`Response quality = 1.00` phản ánh câu từ chối lịch sự, đúng ngữ pháp nhưng không có dữ kiện). Ngược lại, `AdvancedAgent` đạt tuyệt đối `1.00` recall (`14/14` câu ở Standard, `3/3` câu ở Stress) kể cả qua các câu đính chính nơi ở (`Đà Nẵng` $\rightarrow$ `Huế` ở Standard; `Huế` $\rightarrow$ `Đà Nẵng` ở Stress), đính chính nghề nghiệp (`backend engineer` $\rightarrow$ `MLOps engineer`) và nhiễu (`Hà Nội`, `product manager`).
- **Tại sao Advanced tốn nhiều Prompt tokens hơn ở hội thoại ngắn (Standard)?**
  Ở bộ Standard, mỗi hội thoại chỉ dài ~10 câu ngắn (~150–200 tokens), chưa bao giờ vượt ngưỡng `compact_threshold_tokens = 600` (`Compactions = 0`). Do đó, Advanced chưa phát huy được lợi thế nén lịch sử nhưng lại phải gánh chi phí cố định (overhead) là chèn nội dung `User.md` (tăng dần lên `673 bytes` $\approx 130$ tokens) vào **mỗi lượt** trong tổng số `115` lượt (`101` training + `14` recall). Kết quả là `Prompt tokens processed` của Advanced đạt `26,709` so với `12,239` của Baseline. Đây là đánh đổi điển hình: chấp nhận chi phí prompt cố định ở phiên ngắn để đổi lấy khả năng cá nhân hóa xuyên phiên.
- **Compact memory thay đổi tải ngữ cảnh thế nào ở hội thoại dài (Stress)?**
  Ở bộ Long-Context Stress (16 lượt văn bản dài thảo luận 4 bản tin NASA/WMO/BC), Baseline tích lũy toàn bộ lịch sử theo cấp số cộng mỗi lượt khiến tổng ngữ cảnh xử lý tăng bậc hai $O(N^2)$ lên tới **`21,815` prompt tokens** (gấp `8` lần lượng văn bản hội thoại thực tế `2,726` tokens). Trong khi đó, Advanced kích hoạt **`15` lần nén**, giữ phần `messages` nguyên văn chỉ gồm `4` message gần nhất cộng với `summary` có kích thước chặn trên và `User.md` gọn (`537 bytes`). Nhờ biến chi phí mỗi lượt từ tăng tuyến tính thành xấp xỉ hằng số $O(1)$ (tổng tích lũy $O(N)$), Advanced kéo `Prompt tokens processed` xuống chỉ còn **`9,583` tokens — tiết kiệm 56.1%** so với Baseline mà vẫn bảo toàn `1.00` recall.
- **Chi phí tăng trưởng bộ nhớ, rủi ro sai lệch và giới hạn offline:**
  - *Memory growth:* `User.md` tăng lên `673 bytes` (Standard) và `537 bytes` (Stress). Nhờ lưu theo slot có cấu trúc và gộp khử trùng lặp (`_merge_phrases`), kích thước file hội tụ ổn định thay vì phình tuyến tính theo số lượt chat.
  - *Rủi ro lưu fact sai & mất thông tin khi nén:* Bộ trích xuất dựa trên luật cú pháp tiếng Việt có thể bỏ sót các cách diễn đạt ẩn dụ/ngoài mẫu hoặc hiểu nhầm câu trần thuật phức tạp không có từ khóa phủ định tường minh. Tương tự, `summarize_messages` cắt gọn các lượt thảo luận dài xuống 96 ký tự và giữ tối đa 6 mục gần nhất nên các chi tiết số liệu phụ (ví dụ độ cao chính xác 29,500 feet của X-59) sẽ bị lược bỏ khỏi `summary` sau nhiều chu kỳ nén.
  - *Giới hạn của chấm điểm so khớp chuỗi:* `recall_points` chỉ kiểm tra sự xuất hiện của chuỗi con kỳ vọng; nếu một agent liệt kê cả thông tin cũ lẫn mới (*"Bạn ở Đà Nẵng và Huế"*), phép đo chuỗi đơn thuần vẫn cho `1.0` dù sai bản chất. Vì vậy bài làm phải kiểm chứng kép bằng các assertion phủ định (`not in`) trong bộ test.

### 2. Bốn test cá nhân, test mở rộng ngoài dataset và nhật ký bắt lỗi
Trong [`lab/tests/student/test_agents.py`](../../lab/tests/student/test_agents.py), tôi đã triển khai đầy đủ 4 hàm kiểm thử cốt lõi cùng 2 bài kiểm thử mở rộng ngoài dataset (tất cả sử dụng `tmp_path` độc lập và `force_offline=True`):
1. `test_user_markdown_read_write_edit`: Kiểm chứng vòng đời tạo mới, đọc lại qua instance `UserProfileStore` mới, `edit_text` chỉ thay đúng lần xuất hiện đầu tiên, trả `False` khi chuỗi không tồn tại, khớp kích thước byte UTF-8, cô lập giữa hai user và chặn đường dẫn `../escape_outside` bằng `ValueError`.
2. `test_compact_trigger`: Hạ ngưỡng `compact_threshold_tokens = 90`, `keep_messages = 2`, đẩy chuỗi tin nhắn dài và xác nhận `compactions >= 2`, 2 message cuối được giữ nguyên văn đúng thứ tự, `summary` bảo toàn tên/nơi ở từ lượt đầu tiên và không ảnh hưởng sang `thread_beta`.
3. `test_cross_session_recall`: Dùng nhân vật mới hoàn toàn ngoài dataset (*Hoàng Minh Đức, Quy Nhơn, data scientist, trà ô long*), kiểm chứng cả hai agent đều nhớ trong `session_1`, nhưng khi tạo instance mới và hỏi ở `session_2` thì chỉ `AdvancedAgent` nhớ đầy đủ 4 thuộc tính còn `BaselineAgent` quên hoàn toàn (`memory_file_size == 0`).
4. `test_compact_reduces_prompt_load_on_long_thread`: Chạy 30 lượt báo cáo vận hành dài cho cả hai agent, kiểm chứng `AdvancedAgent` nén $\ge 10$ lần và giảm hơn 50% `prompt_token_usage` so với `BaselineAgent`.
5. `test_out_of_dataset_corrections_noise_and_shared_thread_names` *(ngoài dataset)*: Kiểm tra đính chính đảo vế (*"Giờ em chuyển sang sống ở Đà Lạt chứ không còn ở Cần Thơ nữa"*), lọc nhiễu đi công tác (*Seoul*) và câu đùa (*bác sĩ*), đồng thời cho hai user khác nhau dùng chung cùng một `thread_id = "shared_thread"` để chứng minh không rò rỉ dữ liệu.
6. `test_benchmark_reproducibility_with_clean_state` *(ngoài dataset)*: Xác nhận hai lần chạy `run_agent_benchmark` trên hai thư mục tạm riêng trả về `BenchmarkRow` bằng nhau tuyệt đối.

- **Log bằng chứng chạy thật:**
  - Core autograder (`27 passed`): [`lab/results/pytest-core.txt`](../../lab/results/pytest-core.txt)
  - Student & Bonus tests (`10 passed`: 6 test ở `test_agents.py` + 4 test ở `test_bonus.py`): [`lab/results/pytest-student.txt`](../../lab/results/pytest-student.txt)
  - Toàn bộ suite offline (`57 passed`, bao gồm 20 smoke/frozen + 27 autograder + 10 student/bonus).
- **Lỗi thực tế phát hiện được và cách khắc phục:**
  Khi viết và chạy hai test ngoài dataset `test_cross_session_recall` và `test_out_of_dataset_corrections_noise_and_shared_thread_names` với các câu ghép tiếng Việt tự nhiên như *"Hiện tôi đang sống ở Quy Nhơn và làm data scientist"* và *"Anh sống ở Vũng Tàu và làm frontend developer"*, test báo lỗi thiếu nghề nghiệp (`AssertionError: assert 'frontend developer' in 'tên: bùi hải nam; nơi ở hiện tại: vũng tàu.'`) dù trước đó toàn bộ 27 test autograder đều đã pass. Nguyên nhân là biểu thức chính quy `_extract_profession_from_clause` ban đầu yêu cầu phải có đại từ chủ ngữ (`mình|tôi|em|anh|chị`) đứng ngay trước động từ `làm`, bỏ sót hiện tượng tỉnh lược chủ ngữ sau liên từ `và` trong câu ghép tiếng Việt (trong dataset mẫu, nghề nghiệp ở `conv-06` được cập nhật qua cụm *"chuyển sang MLOps engineer"* nên không bộc lộ lỗi này). Tôi đã bổ sung nhánh liên từ `và` vào mẫu nhận diện vị ngữ nghề nghiệp trong `lab/src/memory_store.py`, chạy lại toàn bộ 6 student tests và 27 autograder tests đều pass 100%.

---

## Bonus và tự đánh giá

Tôi đã triển khai đầy đủ cả ba phần mở rộng **B1, B2, B3** trong các module được phép sửa mà vẫn giữ 100% tính tương thích offline (người chấm không cần cài SDK live hay có API key vẫn chạy pass toàn bộ `57/57` test).

### 1. B1 — Confidence Threshold có tác dụng (+3 điểm)
- **Thiết kế (`score_clause_confidence` & `extract_profile_updates_with_confidence` trong `lab/src/memory_store.py`):**
  Mỗi fact ứng viên được gán điểm độ tin cậy $c \in [0.0, 1.0]$ dựa trên dấu hiệu ngôn ngữ học:
  - *Tin cậy thấp (`0.45`)*: chứa từ khóa dè dặt/phân vân (`có lẽ`, `hình như`, `chưa chắc`, `không chắc`, `đang phân vân`, `tạm thời nghĩ`, `đoán là`).
  - *Dự định chưa xác nhận (`0.55`)*: `đang cân nhắc chuyển`, `dự định sắp tới`, `có ý định`.
  - *Khẳng định thông thường (`0.85`)*: câu trần thuật ngôi thứ nhất rõ ràng.
  - *Khẳng định chắc chắn / đính chính tường minh (`0.95`)*: chứa `đính chính`, `hiện tại`, `chắc chắn`, `yêu thích là`, `tên là`, `chuyển sang`.
  Trong `AdvancedAgent._ingest_and_prepare_turn()`, chỉ những fact đạt `conf >= config.confidence_threshold` (mặc định `0.70`, cấu hình được qua `PROFILE_CONFIDENCE_THRESHOLD`) mới được phép ghi vào `User.md`.
- **Đối chứng trước / sau (`python lab/src/benchmark.py --bonus`, log tại [`lab/results/bonus-b1-b2.txt`](../../lab/results/bonus-b1-b2.txt), kiểm thử tự động tại `test_b1_confidence_threshold_before_and_after`):**

| Configuration                        |   Confidence threshold |   Cross-session recall |   Response quality |   False tentative overwrites |   Memory growth (bytes) |
|--------------------------------------|------------------------|------------------------|--------------------|------------------------------|-------------------------|
| Threshold 0.30 (Permissive / Before) |                   0.30 |                   0.75 |               4.25 |                            1 |                     214 |
| Threshold 0.70 (Balanced / Default)  |                   0.70 |                   1.00 |               5.00 |                            0 |                     209 |
| Threshold 0.90 (Strict)              |                   0.90 |                   0.75 |               4.25 |                            0 |                     159 |

  *Giải thích:* Khi ngưỡng quá thấp (`0.30`), câu phân vân *"Có lẽ sắp tới mình chuyển sang sống ở Đà Lạt, mình chưa chắc lắm"* (`0.45`) ghi đè nhầm nơi ở thật (`Huế`), kéo recall tụt xuống `0.75`. Ngưỡng cân bằng `0.70` chặn hoàn toàn phát ngôn phân vân mà vẫn giữ câu khẳng định thường (`0.85`), đạt `1.00` recall. Ngược lại, đặt ngưỡng quá gắt (`0.90`) làm rơi mất các câu chia sẻ tự nhiên như *"Mình nuôi một bé mèo Anh lông ngắn"* (`0.85 < 0.90`).

### 2. B2 — Memory Decay có kiểm soát (+3 điểm)
- **Thiết kế (`retention_score`, `UserProfileStore.apply_decay` & `record_access` trong `lab/src/memory_store.py`):**
  Metadata thời gian logic (`updated_turn`) và tần suất củng cố (`reinforcements` $r$ khi người dùng nhắc lại cùng fact, `accesses` $a$ khi fact được truy xuất ở câu hỏi recall) được lưu tách biệt ở `profile_meta.json`. Điểm duy trì ký ức tại lượt thứ $t$ tuân theo hàm bán rã có trọng số tần suất:

  $$
  R(t) = c \cdot 2^{-\frac{\max(0,\; t - t_0)}{\tau \cdot (1 + \alpha (r + 0.5 a))}}
  $$

  Trong đó $\tau$ là chu kỳ bán rã cơ sở (`decay_ttl_turns`, bật được qua tham số hoặc biến môi trường `MEMORY_DECAY_TTL_TURNS`) và $\alpha = 0.6$. Khi $R(t) < 0.35$, các mục cũ không được củng cố bị cắt tỉa khỏi `User.md` (hỗ trợ cắt tỉa tới từng phần tử con của `interests` và `response_style`, đồng thời bảo vệ danh tính cốt lõi `name`).
- **Đối chứng trên 101 lượt Standard Suite (`python lab/src/benchmark.py --bonus`, log tại [`lab/results/bonus-b1-b2.txt`](../../lab/results/bonus-b1-b2.txt), unit test `test_b2_controlled_decay_preserves_reinforced_and_prunes_stale` & `test_b2_aggressive_decay_risk_forgets_still_valid_fact`):**

| Decay Policy                      | Half-life (turns) |   Cross-session recall |   Response quality |   Memory growth (bytes) |   Prompt tokens processed |
|-----------------------------------|-------------------|------------------------|--------------------|-------------------------|---------------------------|
| No Decay (TTL = None)             |               Inf |                   1.00 |               5.00 |                     673 |                     26709 |
| Controlled Decay (TTL = 35 turns) |                35 |                   0.96 |               4.93 |                     508 |                     25602 |
| Aggressive Decay (TTL = 8 turns)  |                 8 |                   0.75 |               4.15 |                      43 |                     18260 |

  *Tác động lên recall và nguy cơ quên fact còn đúng:* Với chu kỳ bán rã có kiểm soát ($\tau = 35$ lượt), các chi tiết chỉ xuất hiện thoáng qua một lần từ đầu chuỗi (như `async Python` ở `conv-01`) tự động được dọn khỏi `User.md`, giúp giảm **24.5% dung lượng hồ sơ** (`673` $\rightarrow$ `508 bytes`) và tiết kiệm hơn `1,100` prompt tokens trong khi các fact được nhắc lại nhiều lần (`Huế`, `MLOps engineer`, `cà phê sữa đá`) có chu kỳ bán rã hiệu dụng kéo dài nên vẫn sống sót (`Recall = 0.96`). Tuy nhiên, nếu đặt bán rã quá ngắn ($\tau = 8$ lượt), ngay cả những sự thật **vẫn còn hiệu lực nhưng người dùng ít nhắc lại liên tục** (như món ăn yêu thích `mì Quảng` hay thú cưng `corgi` không được nhắc ở `conv-09`) cũng bị xóa nhầm trước khi tới câu hỏi tổng hợp `conv-10`, làm recall sụt mạnh xuống `0.75`.

### 3. B3 — Live LLM Mode (+4 điểm)
- **Thiết kế (`agent_baseline.py` & `agent_advanced.py`):**
  - Sử dụng `build_chat_model(self.config.model)` cùng `message_text`, `turn_messages`, `input_tokens_from_usage` từ `model_provider.py`. Mọi import `langchain` / `langgraph` đều thực hiện **lazy** bên trong nhánh live để môi trường core offline không cần cài SDK hay API key.
  - `BaselineAgent` dùng `create_agent` + `InMemorySaver` giới hạn trong phạm vi `thread_id`. `AdvancedAgent` kết hợp middleware trích xuất + compact lịch sử dài với dynamic system prompt tiêm `User.md` + `summary` và gắn 3 `@tool` thao tác trực tiếp trên hồ sơ (`read_user_profile`, `upsert_user_profile_fact`, `edit_user_profile_text`), kèm cơ chế retry backoff khi gặp mã `429`.
  - Cách tái hiện an toàn: Cài đặt thư viện live trong môi trường ảo tách biệt ngoài repo, đặt `GEMINI_API_KEY` qua biến môi trường hệ thống (không lưu `.env` vào Git) và chạy `python lab/src/benchmark.py --live-compare` với `LLM_PROVIDER=gemini`, `LLM_MODEL=gemini-3.5-flash-lite` trên tập hội thoại giả lập `conv-01` + `conv-03` (20 lượt, có đính chính nơi ở `Đà Nẵng` $\rightarrow$ `Huế`).
- **Kết quả đối chứng Offline vs Live (log đã lọc sạch secret tại [`lab/results/bonus-live.txt`](../../lab/results/bonus-live.txt), kiểm thử mock offline tại `test_b3_live_mode_provider_wiring_and_token_accounting_offline_mock`):**

| Agent (Mode)       |   Agent tokens (est) |   Prompt tokens (est) | Provider input tokens (API) |   Cross-session recall |   Response quality |   Memory growth (bytes) | Wall time |
|--------------------|----------------------|-----------------------|-----------------------------|------------------------|--------------------|-------------------------|-----------|
| Baseline (Offline) |                  481 |                  2263 | N/A (offline)               |                   0.00 |               1.00 |                       0 |     0.04s |
| Advanced (Offline) |                  459 |                  3989 | N/A (offline)               |                   1.00 |               5.00 |                     457 |     0.09s |
| Baseline (Live)    |                 1815 |                  6135 | 7962                        |                   0.00 |               0.85 |                       0 |    48.00s |
| Advanced (Live)    |                 3546 |                 11108 | 28153                       |                   1.00 |               5.00 |                     777 |    85.98s |

  *So sánh Offline/Live, chi phí và rủi ro thực tế:*
  1. **Chất lượng câu trả lời tự nhiên:** `Advanced (Live)` đạt `1.00` recall giống bản offline nhưng diễn đạt tự nhiên hơn hẳn (*"Chào DũngCT, bạn hiện đang ở Huế và làm backend engineer cho startup AI"*), trong khi `Baseline (Live)` vẫn đạt `0.00` ở phiên mới vì không có `User.md`.
  2. **Chênh lệch giữa ước lượng ký tự và hóa đơn API thực tế:** Ở `Advanced (Live)`, hàm ước lượng tính `11,108` prompt tokens nhưng số `input_tokens` thực tế từ API Gemini lên tới **`28,153` tokens (gấp 2.53 lần)**. Nguyên nhân là mỗi lần LLM quyết định gọi tool cập nhật `User.md` sẽ phát sinh **2 vòng gọi API liên tiếp** trong cùng một lượt chat, cộng thêm chi phí token cố định của JSON Schema mô tả 3 hàm `@tool`.
  3. **Độ trễ, giới hạn tốc độ (Rate Limit) và rủi ro Tool Hallucination:** Thời gian chạy 20 lượt tăng từ `0.09s` (offline) lên `85.98s` (live). Đặc biệt, model `gemini-3.5-flash-lite` áp dụng sampling mặc định cố định (bỏ qua `temperature=0`), tạo ra tính bất định giữa các lần chạy: ở lượt cuối `conv-03` (*"Bạn nhớ giúp mình là thông tin nơi ở đã thay đổi"*), LLM từng tự suy diễn gọi tool `upsert_user_profile_fact` truyền chuỗi mơ hồ `"Chưa cập nhật"` đè mất `"Huế"`. Việc bổ sung bộ lọc từ chối giá trị placeholder trong tool đã chặn đứng rủi ro ghi đè hỏng dữ liệu này.

### 4. Bảng tự đánh giá riêng theo Rubric (`docs/RUBRIC.md`)

- **Điểm bắt buộc: `100 / 100`**
- **Điểm Bonus: `+10 / 10`**

| Mã | Tiêu chí | Điểm tối đa | Tự đánh giá | Bằng chứng đối chiếu |
|---|---|---:|---:|---|
| C1 | CP1 — estimator dùng chung, ổn định | 5 | 5 | `estimate_tokens` trong `memory_store.py`, pass 4 case `test_estimator_contract` |
| C2 | CP1 — CRUD hồ sơ và đường dẫn user | 10 | 10 | `UserProfileStore`, chống thoát thư mục gốc, pass `test_profile_crud_and_user_isolation`, `test_profile_path_containment` |
| C3 | CP1 — compact có tác dụng | 15 | 15 | `CompactMemoryManager` + `summarize_messages` bảo toàn fact qua nhiều lần nén, giảm 56.1% prompt ở Stress |
| C4 | CP2 — Baseline và counter | 10 | 10 | `agent_baseline.py`, nhớ cùng thread, quên thread mới, không tạo `User.md` |
| C5 | CP3 — persistent recall | 15 | 15 | `agent_advanced.py` đọc trực tiếp từ `User.md` qua instance mới, tính đủ profile + summary + recent vào prompt |
| C6 | CP3 — correction, nhiễu, tách user | 10 | 10 | Ghi đè fact cũ khi correction, lọc câu hỏi/đi họp/câu đùa, tách user cả ở file lẫn `_scoped_thread_id` |
| C7 | CP4 — định nghĩa chỉ số | 10 | 10 | `recall_points` (NFC + casefold), công thức `heuristic_quality` 0–5 rõ ràng, đủ 6 cột |
| C8 | CP4 — giao thức benchmark | 10 | 10 | `benchmark.py` hỏi recall trên fresh thread riêng ngay sau từng conversation, `TemporaryDirectory` sạch, lặp lại 100% |
| C9 | CP5 — test cá nhân | 5 | 5 | 10 test thực chất (6 ở `test_agents.py` + 4 ở `test_bonus.py`), log `pytest-student.txt` |
| C10 | CP5 — báo cáo và bằng chứng | 10 | 10 | Báo cáo `2A202603749_TrieuQuocKhanh.md` đủ phân tích và các file log thật trong `lab/results/` |
| **Tổng bắt buộc** | | **100** | **100 / 100** | |
| B1 | Bonus — Confidence threshold có tác dụng | +3 | +3 | `score_clause_confidence`, test `test_b1_...`, bảng trước/sau `0.30 vs 0.70 vs 0.90` ở `bonus-b1-b2.txt` |
| B2 | Bonus — Memory decay có kiểm soát | +3 | +3 | `retention_score` + `apply_decay`, test thời gian/tần suất & rủi ro quên fact đúng, bảng ở `bonus-b1-b2.txt` |
| B3 | Bonus — Live mode | +4 | +4 | Lazy LangChain/Gemini wiring + `User.md` tools, log sạch secret `bonus-live.txt`, phân tích chi phí API & rủi ro |
| **Tổng Bonus** | | **+10** | **+10 / 10** | |

---

## AI, tài liệu tham khảo và khó khăn

- **Khai báo sử dụng công cụ AI:** Sử dụng trợ lý AI **Antigravity (Gemini)** để hỗ trợ đọc hiểu cấu trúc hợp đồng kiểm thử (`docs/contracts.md`), gợi ý biểu thức chính quy tách mệnh đề tiếng Việt cho bài toán đính chính/lọc nhiễu, rà soát các ca biên trong unit test và định dạng bảng biểu báo cáo. Toàn bộ mã nguồn, kết quả chạy pytest và số liệu benchmark đều được chạy trực tiếp trên môi trường `.venv` cục bộ, đối chiếu thực tế với nội dung `User.md` sinh ra và kiểm tra chéo bằng `check_frozen.py`.
- **Tài liệu tham khảo:**
  1. Tài liệu nội bộ của đề bài: `docs/RULES.md`, `docs/CHECKPOINTS.md`, `docs/contracts.md`, `docs/student_guide.md`, `docs/RUBRIC.md`, `docs/SUBMISSION.md`.
  2. Tài liệu tham khảo kiến trúc bộ nhớ Agent trong `docs/references/README.md` (so sánh short-term state, long-term profile store và context summarization).
  3. Tài liệu chuẩn Python `unicodedata` (chuẩn hóa Unicode NFC cho tiếng Việt) và `pathlib.Path.is_relative_to` (chống lỗ hổng Path Traversal).
- **Khó khăn gặp phải và quyết định thiết kế tự giải thích được:**
  1. *Phân biệt đính chính thật với nhiễu trong cùng một câu ghép tiếng Việt:* Người dùng có thể viết mệnh đề mới trước (*"Giờ mình ở Huế chứ không còn ở Đà Nẵng"*) hoặc mệnh đề phủ định trước (*"Mình không còn ở Đà Nẵng, giờ chuyển sang Huế"*), hoặc gài câu đùa ở cuối câu (*"..., nhưng đó chỉ là câu đùa"*). Quyết định tách câu thành từng mệnh đề theo liên từ đối lập kết hợp bộ lọc phủ định/hồi tố ở cả cấp câu lẫn cấp mệnh đề giúp xử lý gọn cả hai chiều mà không cần hardcode theo từng câu của bộ dữ liệu.
  2. *Giữ thông tin ổn định không bị trôi mất khi nén lặp lại nhiều lần:* Nếu `summarize_messages` chỉ giữ $k$ câu gần nhất của phần bị đẩy ra, các thông tin ở đầu cuộc hội thoại dài (như tên người dùng ở lượt 1 trước 20 lượt thảo luận kỹ thuật) sẽ bị đẩy khỏi `summary`. Quyết định tách riêng dòng `Thông tin chính:` kế thừa xuyên suốt các chu kỳ nén song song với danh sách `Lược sử:` giới hạn 6 mục đã giải quyết trọn vẹn bài toán cân bằng giữa độ nhớ và chi phí ngữ cảnh.
