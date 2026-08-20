# BÀI 5: SÁNG TẠO - Thiết kế hệ thống RAG CRM Ticket Assistant hoàn chỉnh (Mức độ Xuất sắc)

## 1. Đề bài
* **Bối cảnh**: Thiết kế và hiện thực hóa một API Endpoint trong Spring Boot cho phép nhân viên CSKH gửi khiếu nại mới, hệ thống tự động tìm kiếm các ticket tương tự đã giải quyết trong quá khứ từ Postgres DB (pgvector), sau đó gọi LLM để soạn thư trả lời gợi ý (Draft Response) kèm theo các tài liệu tham chiếu (References).
* **Yêu cầu kỹ thuật**:
  1. Vẽ sơ đồ luồng dữ liệu ASCII mô tả đầy đủ quy trình xử lý.
  2. Triển khai Java DTO Records: `TicketDto` và `ChatbotResponse`.
  3. Xây dựng dịch vụ `TicketRagService` tích hợp `VectorStore` (PostgreSQL) và `ChatModel`. Thiết lập tham số `SearchRequest` lấy tối đa 3 kết quả, và ngưỡng tương đồng tối thiểu `similarityThreshold` = 0.6.
  4. Triển khai logic kiểm duyệt dữ liệu phòng thủ (Defensive Validation): Nếu kết quả tìm kiếm tương đồng trống (không có ticket nào có độ tương đồng >= 0.6), hệ thống bỏ qua việc gọi LLM, tự động sinh email xin lỗi và thông báo chuyển tiếp thủ công tới chuyên viên cao cấp.
  5. Tối ưu hóa hiệu năng truy vấn database bằng cách sử dụng `@Transactional(readOnly = true)`.
  6. Xây dựng REST Controller `TicketRagController` phơi bày API POST `/api/v1/crm/tickets/draft`.

---

## 2. Khung làm bài của sinh viên

### 2.1. Sơ đồ luồng xử lý dữ liệu ASCII:

```text
 +---------------------------------------+
 |             Client / Agent            |
 +-------------------+-------------------+
                     | (1) POST /api/v1/crm/tickets/draft (newComplaint)
                     v
 +-------------------+-------------------+
 |         TicketRagController           |
 +-------------------+-------------------+
                     | (2) calls ticketRagService.draftResponse(newComplaint)
                     v
 +-------------------+-------------------+
 |          TicketRagService             | <--- [@Transactional(readOnly = true)]
 +-------------------+-------------------+
                     | (3) calls vectorStore.similaritySearch(SearchRequest)
                     |     [topK = 3, similarityThreshold = 0.6]
                     v
       (VectorStore / EmbeddingModel)
                     | (4) converts newComplaint text -> Embedding Vector (1536 dim)
                     v
 +-------------------+-------------------+
 |     PostgreSQL Vector DB (pgvector)   | (Cosine distance search on index)
 +-------------------+-------------------+
                     | (5) returns List<Document> with similarity scores
                     v
 +-------------------+-------------------+
 |          TicketRagService             |
 +-------------------+-------------------+
                     | (6) Defensive Validation Check: is List<Document> empty?
                     |
                     +---> [YES (No match >= 0.6)] --------------------------+
                     |                                                       |
                     +---> [NO (Matches found)]                              v
                     | (7) Build Context-based Prompt         +--------------+--------------+
                     | (8) Call ChatModel.call(Prompt)        | Bypasses LLM, generates     |
                     v                                        | Fallback Apology Email      |
 +-------------------+-------------------+                    +--------------+--------------+
 |            ChatModel (LLM)            |                                   |
 +-------------------+-------------------+                                   |
                     | (9) returns draftEmail                                |
                     v                                                       | (10b) Return
 +-------------------+-------------------+                                   |
 |         Return ChatbotResponse        | <---------------------------------+
 |   (draftEmail, List<TicketDto> refs)  |
 +---------------------------------------+
```

---

### 2.2. Giải pháp thiết kế phòng thủ dữ liệu:
* **Nguyên lý cốt lõi**: Bất kỳ mô hình LLM nào khi nhận được một prompt không có ngữ cảnh hỗ trợ đều dễ rơi vào trạng thái "ảo tưởng" (hallucination) dựa trên tri thức có sẵn trong tập dữ liệu pre-train (ví dụ: tự ý đưa ra hứa hẹn hoàn tiền, chính sách tặng quà).
* **Cơ chế phòng thủ (Defensive Validation)**:
  * Đặt một chốt chặn kiểm duyệt dữ liệu tương đồng ngay sau khi truy vấn `pgvector`.
  * Nếu danh sách kết quả trả về rỗng (độ tương đồng dưới 0.6), dịch vụ sẽ **bỏ qua hoàn toàn việc gọi API của ChatModel**.
  * Thay vào đó, hệ thống lập tức tự sinh một mẫu thư phản hồi chuẩn đã được thiết kế sẵn (Fallback Email), thông báo xin lỗi khách hàng và ghi chú sự việc đã được chuyển tiếp xử lý thủ công tới chuyên gia.
  * Giải pháp này loại bỏ hoàn toàn khả năng LLM tự ý cam kết đền bù voucher hay hoàn trả chi phí sai lệch với chính sách hiện hành của doanh nghiệp khi không tìm thấy tiền lệ xử lý.

---

### 2.3. Mã nguồn Java triển khai RAG Service & REST Controller:

#### Class DTO: `TicketDto.java`
```java
package springboot.ex05.dto;

public record TicketDto(
    String id,
    String title,
    String solution,
    double score
) {}
```

#### Class DTO Response: `ChatbotResponse.java`
```java
package springboot.ex05.dto;

import java.util.List;

public record ChatbotResponse(
    String draftEmail,
    List<TicketDto> references
) {}
```

#### RAG Service: `TicketRagService.java`
```java
package springboot.ex05.service;

import org.springframework.ai.chat.model.ChatModel;
import org.springframework.ai.chat.model.ChatResponse;
import org.springframework.ai.chat.prompt.Prompt;
import org.springframework.ai.document.Document;
import org.springframework.ai.vectorstore.SearchRequest;
import org.springframework.ai.vectorstore.VectorStore;
import org.springframework.stereotype.Service;
import org.springframework.transaction.annotation.Transactional;
import springboot.ex05.dto.ChatbotResponse;
import springboot.ex05.dto.TicketDto;

import java.util.List;
import java.util.stream.Collectors;

@Service
public class TicketRagService {

    private final VectorStore vectorStore;
    private final ChatModel chatModel;

    public TicketRagService(VectorStore vectorStore, ChatModel chatModel) {
        this.vectorStore = vectorStore;
        this.chatModel = chatModel;
    }

    /**
     * Thực hiện luồng RAG tìm kiếm ticket cũ tương đồng để soạn thư nháp gợi ý.
     * Sử dụng transactional read-only để tối ưu hóa truy vấn PostgreSQL.
     */
    @Transactional(readOnly = true)
    public ChatbotResponse draftResponse(String newComplaint) {
        // 1. Cấu hình SearchRequest: lấy tối đa 3 ticket, ngưỡng tương đồng >= 0.6
        SearchRequest searchRequest = SearchRequest.builder()
                .query(newComplaint)
                .topK(3)
                .similarityThreshold(0.6)
                .build();

        // 2. Truy vấn tìm kiếm tương đồng trên pgvector
        List<Document> similarDocuments = vectorStore.similaritySearch(searchRequest);

        // 3. Chốt chặn phòng thủ (Defensive Validation)
        if (similarDocuments == null || similarDocuments.isEmpty()) {
            String fallbackEmail = """
                    Kính gửi Quý khách hàng,
                    
                    Rikkei Retail đã nhận được khiếu nại của Quý khách về sự cố gặp phải. Chúng tôi vô cùng xin lỗi vì sự bất tiện này.
                    Do yêu cầu của Quý khách có tính chất đặc thù và chưa có tiền lệ xử lý tương tự trong hệ thống, chúng tôi đã chuyển tiếp yêu cầu này tới Chuyên viên Hỗ trợ Khách hàng cấp cao để kiểm tra kỹ lưỡng và đưa ra phương án giải quyết tốt nhất trong vòng 24 giờ tới.
                    
                    Xin chân thành cảm ơn sự kiên nhẫn của Quý khách.
                    
                    Trân trọng,
                    Ban Giám đốc Chăm sóc Khách hàng Rikkei Retail
                    """;
            return new ChatbotResponse(fallbackEmail, List.of());
        }

        // 4. Map danh sách Document sang danh sách TicketDto
        List<TicketDto> references = similarDocuments.stream()
                .map(doc -> {
                    String id = doc.getId();
                    String title = (String) doc.getMetadata().getOrDefault("title", "Không có tiêu đề");
                    String solution = doc.getText();
                    Double score = (Double) doc.getMetadata().getOrDefault("distance", 0.0);
                    return new TicketDto(id, title, solution, score);
                })
                .collect(Collectors.toList());

        // 5. Tổng hợp Context và xây dựng Prompt
        String contextText = similarDocuments.stream()
                .map(doc -> String.format("- Ticket ID [%s]: %s\nGiải pháp xử lý: %s\n", 
                        doc.getId(), doc.getMetadata().get("title"), doc.getText()))
                .collect(Collectors.joining("\n"));

        String finalPromptText = String.format("""
                [ROLE]
                Bạn là một chuyên gia Chăm sóc Khách hàng (CSKH) tại tập đoàn bán lẻ công nghệ Rikkei Retail.
                Nhiệm vụ của bạn là soạn một email trả lời khiếu nại mới của khách hàng dựa trên các thông tin giải pháp lịch sử trong ngữ cảnh.
                
                [CONTEXT]
                Dưới đây là khiếu nại mới của khách hàng:
                \"%s\"
                
                Dưới đây là các ticket tương tự đã được giải quyết thành công trong quá khứ để bạn tham khảo:
                %s
                
                [CONSTRAINTS]
                - Bạn PHẢI sử dụng chính xác các bước giải quyết nghiệp vụ ghi nhận trong các ticket tương tự được cung cấp.
                - Tuyệt đối không tự ý hứa đền bù voucher hoặc hoàn tiền nếu thông tin đó không xuất hiện trong ngữ cảnh.
                - Email phản hồi cần có văn phong lịch sự, đồng cảm và rõ ràng.
                """, newComplaint, contextText);

        // 6. Gửi Prompt đến ChatModel LLM
        ChatResponse chatResponse = chatModel.call(new Prompt(finalPromptText));
        String draftEmail = chatResponse.getResult().getOutput().getContent();

        // 7. Trả về kết quả
        return new ChatbotResponse(draftEmail, references);
    }
}
```

#### REST Controller: `TicketRagController.java`
```java
package springboot.ex05.controller;

import org.springframework.web.bind.annotation.*;
import springboot.ex05.dto.ChatbotResponse;
import springboot.ex05.service.TicketRagService;

@RestController
@RequestMapping("/api/v1/crm/tickets")
public class TicketRagController {

    private final TicketRagService ticketRagService;

    public TicketRagController(TicketRagService ticketRagService) {
        this.ticketRagService = ticketRagService;
    }

    /**
     * API Endpoint POST tiếp nhận khiếu nại và sinh thư phản hồi gợi ý.
     * 
     * @param complaintText Văn bản khiếu nại từ khách hàng gửi lên dạng raw body.
     * @return ChatbotResponse chứa thư gợi ý và tham chiếu.
     */
    @PostMapping("/draft")
    public ChatbotResponse generateDraftResponse(@RequestBody String complaintText) {
        return ticketRagService.draftResponse(complaintText);
    }
}
```

---

### 2.4. Giải trình chi tiết luồng xử lý và tối ưu hóa transaction:

1. **Ý nghĩa của `@Transactional(readOnly = true)`:**
   * Việc thiết lập `readOnly = true` cho phương thức truy vấn RAG báo hiệu cho Spring Framework và JPA provider (Hibernate) rằng giao dịch này chỉ thực hiện các thao tác đọc cơ sở dữ liệu mà không có bất kỳ thao tác ghi/cập nhật nào.
   * **Tối ưu hóa của Hibernate**: Hibernate sẽ tắt hoàn toàn cơ chế kiểm tra trạng thái thay đổi đối tượng (Dirty Checking), không lưu giữ ảnh chụp bộ nhớ (Snapshot), giúp giảm thiểu đáng kể việc chiếm dụng bộ nhớ JVM.
   * **Tối ưu hóa của Database (PostgreSQL)**: PostgreSQL sẽ tối ưu hóa cấu trúc khóa (lock levels) trên các table, bỏ qua các khóa ghi (write locks), giúp tăng thông lượng đọc (Read Throughput) của database lên nhiều lần dưới tải hệ thống cao, đặc biệt có ý nghĩa với các truy vấn tìm kiếm Vector Index (như HNSW) tiêu tốn nhiều CPU và RAM.

2. **Cách trích xuất Metadata độ tương đồng (`score`):**
   * Khi `VectorStore` của Spring AI thực hiện tìm kiếm tương đồng trên pgvector, nó tự động tính toán điểm tương đồng (Cosine Similarity hoặc Cosine Distance) và đính kèm vào phần Metadata của đối tượng `Document` trả về dưới khóa `distance`.
   * Lớp dịch vụ đọc điểm số này bằng cú pháp `(Double) doc.getMetadata().getOrDefault("distance", 0.0)` và chuyển đổi thành điểm số tương đối để trả về cho Client, giúp tăng tính minh bạch của dữ liệu hỗ trợ (nhân viên CSKH có thể thấy rõ ticket lịch sử tham chiếu khớp bao nhiêu % với khiếu nại hiện tại).
