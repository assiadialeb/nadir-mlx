import Foundation

/// The models and the memory shown in the menu bar.
public struct MenuContent: Decodable, Equatable, Sendable {
    public struct Model: Decodable, Equatable, Sendable {
        public let id: Int
        public let name: String
        /// Kind and state, for example "Text, running".
        public let detail: String
        public let isOn: Bool
        /// What turning it off means for the apps that use it.
        public let offNote: String
    }

    struct Memory: Decodable, Equatable, Sendable {
        let usedGb: Double
        let totalGb: Int?
    }

    /// What to enter in an app to use the models.
    public let address: String
    public let models: [Model]
    let memory: Memory

    init?(json: Data) {
        let decoder = JSONDecoder()
        decoder.keyDecodingStrategy = .convertFromSnakeCase
        guard let content = try? decoder.decode(Self.self, from: json) else { return nil }
        self = content
    }

    public var memoryText: String? {
        memory.totalGb.map { "\(Int(memory.usedGb.rounded())) GB of \($0) GB used by models" }
    }
}
