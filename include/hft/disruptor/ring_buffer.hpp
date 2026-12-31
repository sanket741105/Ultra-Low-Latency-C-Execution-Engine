#pragma once

#include "hft/disruptor/sequence.hpp"

#include <bit>
#include <cstdint>
#include <memory>

namespace hft::disruptor {

/// Pre-allocated circular RingBuffer with power-of-two capacity for bitwise index masking.
template <typename EventT, std::size_t Capacity>
class RingBuffer {
    static_assert(Capacity >= 2 && std::has_single_bit(Capacity),
                  "RingBuffer Capacity must be a power of two >= 2");

public:
    static constexpr std::size_t kCapacity = Capacity;
    static constexpr std::size_t kIndexMask = Capacity - 1;

    RingBuffer() : entries_(std::make_unique<EventT[]>(Capacity)) {}

    RingBuffer(const RingBuffer&) = delete;
    RingBuffer& operator=(const RingBuffer&) = delete;

    [[nodiscard]] static constexpr std::size_t capacity() noexcept { return Capacity; }

    [[nodiscard]] inline EventT& get(std::int64_t sequence) noexcept {
        return entries_[static_cast<std::size_t>(sequence) & kIndexMask];
    }

    [[nodiscard]] inline const EventT& get(std::int64_t sequence) const noexcept {
        return entries_[static_cast<std::size_t>(sequence) & kIndexMask];
    }

private:
    std::unique_ptr<EventT[]> entries_;
};

}  // namespace hft::disruptor
